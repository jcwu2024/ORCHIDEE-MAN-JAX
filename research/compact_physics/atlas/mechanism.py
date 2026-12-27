"""Fixed, real plant inputs: isolate the old domain predicate and compare NPP at the source boundary."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.stomate import carbon_kernels as full
from research.monthly_coarse_graining import carbon_pilot as pilot
from research.monthly_coarse_graining import compact_carbon as carbon
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import negative_gpp
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment
from . import source


def legacy(db, link):
    name, pin = link
    verify(Path(name).name == name and name.startswith("legacy-") and len(pin) == 64, "legacy location")
    folder = db.root / source.OUT / name
    report = store.sealed(folder, pin)[0]
    verify(
        report["snapshot"] == source.PIN
        and report["runtime"] == db.record["runtime"]
        and report["legacy_model"] == db.model
        and list(report["sites"]) == db.failed
        and report["diagnostic"]
        and not report["usable_for_restart"],
        "wrong diagnostic",
    )
    db.record.update(legacy=link, diagnostic=True, sites={})
    return folder, report["sites"]


def observation(folder, case, row):
    verify(
        row["identity"] == case.identity and row["original"] == case.db.rows[case.site]["physical-01"][1], "wrong event"
    )
    data = pkg.read_npz(folder / (case.site + ".npz"), row["observations"])
    col = pkg.rebuild({k: v for k, v in data.items() if k.startswith("column.")})["column"]
    verify(int(col.clock) == row["entry_clock"], "day boundary")
    f = {k[8:]: v for k, v in data.items() if k.startswith("forcing.")}
    return col, carbon.CompactCarbonForcing(**f) if f else None


def calc(plant, f, params, geo):
    old, d = carbon.carbon_step(plant, f, params, geo)
    signed, c = negative_gpp.carbon_step(plant, f, params, geo)
    g, _, _, _, _, air, root, _ = carbon.fold(f, params[1], geo.root_weights)
    stock = plant.carbon
    parts = carbon.maintenance_parts(stock[:12], air, root)
    frac = pilot.fractions(stock[0], stock[12], c.resource, params[2])

    def pad(v):
        return jnp.zeros((1, 14, *v.shape), dtype=v.dtype).at[0, 13].set(v)

    # Full JAX npp_calc, conditional on exactly the same measured maintenance,
    # allocation fractions, day mass, and starting stocks. Not a full column.
    native = full.npp_closed_update(
        pad(stock[:12])[:, :, :, None],
        pad(g),
        pad(frac),
        pad(parts),
        pad(jnp.array(True)),
        jnp.full((14,), 0.28),
        min_stomate=pilot.FLOOR,
    )
    _, b = jax.lax.cond(
        g < 0,
        lambda: negative_gpp.negative_day(stock, g, parts, c.resource, params[2:]),
        lambda: pilot.day(stock, jnp.concatenate((g[None], parts, c.resource[None])), params[2:]),
    )
    after = stock[:12] - b.draw + b.allocation + b.credit
    delta = jnp.concatenate(
        (
            after - native.biomass[0, 13, :, 0],
            b.allocation - native.bm_alloc[0, 13, :, 0],
            jnp.stack(
                [
                    c.npp - native.npp[0, 13],
                    c.resp_maint - native.resp_maint[0, 13],
                    c.resp_growth - native.resp_growth[0, 13],
                ]
            ),
        )
    )
    return old, d, signed, c, parts, b, delta, native.biomass_before_alloc[0, 13, :, 0]


def reasons(plant, f, params, geo, out, d):
    # Same named terms as compact_carbon 175-180 and 222-233. Report all, not just the first.
    def stock(x):
        return dict(
            finite=np.isfinite(x).all(),
            nonnegative=(x >= 0).all(),
            leaf=x[0] > carbon.FLOOR,
            heart=x[3] > 0,
            fractions=abs(np.sum(x[17:]) - 1) < 1e-10,
        )

    checks = {
        k + "_" + name: ok for k, x in (("prior", plant.carbon), ("next", out.carbon)) for name, ok in stock(x).items()
    }
    checks.update(
        gpp_nonnegative=d.gpp >= 0,
        stress_lower=f.vegstress.min() >= 0,
        stress_upper=f.vegstress.max() <= 1 + 2 * geo.root_weights.size * carbon.EPS,
        hum_lower=f.shumdiag.min() >= 0,
        hum_upper=f.shumdiag.max() <= 1,
        parameters=params[0] >= 0 and 0 <= params[2] <= 0.8 and params[3] > 0,
        height=plant.height > 0,
        lai=abs(plant.lai - 0.0153 * plant.carbon[0]) < 1e-10,
        finite=all(
            np.isfinite(x).all() for x in (*plant[:-1], *f, params, d.agb, d.bgb, d.balance, d.resource, out.vcmax)
        ),
    )
    return [k for k, v in checks.items() if not v]


def check(plant, f, params, geo, result):
    old, d, signed, c, parts, b, diff, before = result
    invalid = reasons(plant, f, params, geo, old, d)
    verify(bool(d.valid) == (not invalid), "unaccounted plant predicate")
    verify(np.max(np.abs(diff)) < 1e-8, "different NPP boundary")
    return dict(
        failed_predicates=invalid,
        gpp=float(d.gpp),
        negative_steps=int((f.gpp < 0).sum()),
        positive_steps=int((f.gpp > 0).sum()),
        stress_max=float(f.vegstress.max()),
        hum_min=float(f.shumdiag.min()),
        hum_max=float(f.shumdiag.max()),
        entry=plant.carbon.tolist(),
        old_exit=old.carbon.tolist(),
        signed_exit=signed.carbon.tolist(),
        old_balance=float(d.balance),
        signed_balance=float(c.balance),
        old_available=float(d.available_carbon),
        signed_available=float(c.available_carbon),
        signed_valid=bool(c.valid),
        demand=float(parts.sum()),
        full_before_reserve=float(before[7]),
        debit=float(b.draw[7]),
        reserve_credit=float(b.credit[7]),
        all_credit=b.credit.tolist(),
        signed_rm=float(c.resp_maint),
        signed_npp=float(c.npp),
        signed_growth=float(c.resp_growth),
        npp_max_abs=float(np.max(np.abs(diff))),
        old_minus_signed=(old.carbon[:12] - signed.carbon[:12]).tolist(),
        fractions_error=float(signed.carbon[17:].sum() - 1),
    )


def run(args, record):
    db = source.Snapshot(args.root, record)
    folder, rows = legacy(db, args.candidate)
    solve = jax.jit(calc)
    for s, r in rows.items():
        if r["kind"] == "transition":
            continue
        case = source.Input(db, s)
        col, f = observation(folder, case, r)
        verify(r["day"] != 1, "annual entry needs firstcall reset")
        operands = (col.plant, f, case.start["params"], case.start["site"].geometry)
        result = jax.device_get(solve(*operands))
        fact = check(*operands, result)
        np.testing.assert_allclose(fact["gpp"], r["gpp"], atol=1e-13, rtol=0)
        verify(fact["failed_predicates"], "legacy rejection missing")
        record["sites"][s] = fact
        print(
            s, fact["failed_predicates"], fact["signed_valid"], fact["reserve_credit"], fact["npp_max_abs"], flush=True
        )
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
