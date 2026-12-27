"""Conditional survival bound only. This does not predict a future clock or admit a tiny leaf."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import leaf_tail, leaf_tail_check
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment
from . import census, mechanism, source

KERNEL = "4d513c7b304b9eb2f475fd303e07886cafa2cf86509fd1325cdbe195fa7f108c"


def limit(stock, remaining):
    """With no new leaves, VMAX migration is a convex mixture with nondecreasing minimum age.
    turn 577–655 gives product_i(1 - f_i * rate_i) <= exp(-rate_min * sum_i(f_i)).
    Omit mortality for a conservative upper bound. Arithmetic here is in log mass.
    """
    x = np.asarray(stock)
    verify(
        x.shape == (21,)
        and np.isfinite(x).all()
        and (x >= 0).all()
        and 0 < x[0] <= 1e-8
        and abs(x[17:].sum() - 1) < 1e-10
        and remaining > 0,
        "tiny leaf input",
    )
    age = float(x[13:17].min())
    verify(age > 365, "all age groups must be above the turnover gate")
    rate = min(0.99, (age / 730.0) ** 4 / 730.0)
    lower = rate * (1 - 1e-10)
    cutoff = 0.5 * math.log(np.finfo(np.float64).tiny)
    n = math.floor((math.log(x[0]) - cutoff) / lower) + 1
    return dict(
        min_age=age,
        rate_min=rate,
        remaining_days=remaining,
        log10_upper_2010=(math.log(x[0]) - lower * remaining) / math.log(10.0),
        log10_representation_cutoff=cutoff / math.log(10.0),
        latest_exit_by_days=n,
        insufficient=bool(n <= remaining),
    )


@jax.jit
def isolate(plant, f, params, geometry):
    """Conditional leaf subsystem, no hydrology, future meteorology, or yearly reset.

    Hold the *measured* event's zero-GPP forcing fixed. For positive depleted
    evergreen leaves, NPP has no leaf allocation, gap has constant mortality
    and turn uses the prescribed tree age. Diagnostics cannot be restarted.
    """

    def native(state):
        tail, diag = leaf_tail.tail_step(state, f, params, geometry)
        full, stages = leaf_tail_check.native_day(state, f, params, geometry, diag.resource)
        leaf = state._replace(
            carbon=full["carbon"], lai=full["lai"], vcmax=full["vcmax"], veget=1 - jnp.exp(-full["lai"])
        )
        return leaf, stages, tail, diag

    initial, _, _, diag = native(plant)
    result = initial.carbon
    low = jnp.sqrt(jnp.finfo(result.dtype).tiny)

    def advance(carry):
        i, old, first_bare, bad, max_rel = carry
        x, stages, tail, obs = native(old)
        stock = x.carbon
        # Observe the candidate from the same full-carbon dawn, never feed it back.
        days = i + 1
        bare = jnp.where((first_bare < 0) & (x.veget == 0), days, first_bare)
        scale = jnp.abs(tail.carbon[0] - stock[0]) / stock[0]
        bucket = stock[17:]
        valid = (
            jnp.isfinite(stock).all()
            & (stock[0] > 0)
            & (stock[0] < old.carbon[0])
            & (obs.gpp == 0)
            & (stages["npp_stock"][0] == old.carbon[0])
            & (jnp.min(stock[13:17]) >= jnp.min(result[13:17]) - 1e-9)
            & (bucket.min() >= 0)
            & (jnp.abs(bucket.sum() - 1) < 1e-10)
        )
        valid = valid & (obs.valid | (stock[0] < low))
        return days, x, bare, bad | (~valid), jnp.maximum(max_rel, scale)

    def ready(c):
        return (c[0] < 18250) & (c[1].carbon[0] >= low) & (~c[3])

    count, end, first_bare, bad, rel = jax.lax.while_loop(ready, advance, (0, initial, -1, ~diag.valid, 0.0))
    return result, count, end.carbon[0], first_bare, bad, rel


def run(args, record):
    db = source.Snapshot(args.root, record)
    rows = store.sealed(args.root / source.OUT / "carbon-01", KERNEL)[0]["sites"]
    facts = store.sealed(args.root / source.OUT / "plant-01", census.LOCAL["plant-01"])[0]["sites"]
    record.update(
        kernel=KERNEL,
        plant=census.LOCAL["plant-01"],
        sites={},
        diagnostic=True,
        assumption="no new leaf tissue, tree turnover, normalized positive leaf fractions, only while in represented domain",
    )
    folder = args.root / source.OUT / "legacy-01"
    legacy = store.sealed(folder, census.LOCAL["legacy-01"])[0]["sites"]
    record.update(
        legacy=census.LOCAL["legacy-01"],
        usable_for_restart=False,
        isolation="only a leaf recurrence, repeating same measured daily forcing, no inferred future weather or plant forecast",
    )
    for s, a in rows.items():
        if a["gpp"] != 0:
            continue
        case = source.Input(db, s)
        values = dict(line.split(" = ", 1) for line in case.deck.decode().splitlines())
        verify(
            all(
                values[k] == v
                for k, v in dict(
                    STOMATE_OK_DGVM="FALSE",
                    LPJ_GAP_CONST_MORT="TRUE",
                    OK_LAIDEV__00014="FALSE",
                    SENESCENCE_TYPE__00014="none",
                ).items()
            )
            and float(values["LEAFAGECRIT__00014"]) == 730
            and int(values["PFT_TO_MTC__00014"]) == 2
            and int(values["PHENO_TYPE__00014"]) == 1,
            "different leaf law",
        )
        verify(
            a["pre_lai"] < 0.01
            and a["post_lai"] < 0.01
            and not facts[s]["positive_steps"]
            and not facts[s]["negative_steps"]
            and a["isolated_tail"]["valid"]
            and not a["valid"]
            and a["clock"] % 48 == 0,
            "not a depleted case",
        )
        record["sites"][s] = dict(
            input=case.pins["input"], clock=a["clock"], **limit(a["native_exit"], (876000 - a["clock"]) // 48)
        )
        col, f = mechanism.observation(folder, case, legacy[s])
        np.testing.assert_array_equal(f.gpp, 0)
        first, count, leaf, bare, bad, rel = jax.device_get(
            isolate(col.plant, f, case.start["params"], case.start["site"].geometry)
        )
        np.testing.assert_allclose(first, a["native_exit"], rtol=1e-12, atol=0)
        row = record["sites"][s]
        row.update(
            projection_exit=int(count),
            projected_leaf=float(leaf),
            veget_zero=int(bare),
            bad_projection=bool(bad),
            local_max_relative=float(rel),
        )
        verify(
            not bad and 0 < leaf < math.sqrt(np.finfo(float).tiny) and 0 < count <= row["latest_exit_by_days"],
            "isolated exit not explained by relative-form boundary",
        )
        print(s, record["sites"][s]["latest_exit_by_days"], record["sites"][s]["remaining_days"])
    db.finish()


if __name__ == "__main__":
    experiment.execute(run)
