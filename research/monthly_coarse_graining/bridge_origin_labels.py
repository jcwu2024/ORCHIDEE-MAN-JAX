"""Training labels from the original clock-zero compact physical column."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from . import bridge_cold_model as cold
from . import bridge_cold_run, daily_labels
from . import compact_carbon as cc
from . import compact_model as physics
from .delivery_capture import verify

HALF_HOUR = (
    "humrel",
    "qsurf",
    "growth",
    "gpp",
    "gsmean",
    "active",
    "transpir",
    "wet",
    "bare",
    "temp_sol",
)
PROFILES = ("stempdiag", "shumdiag")
DAWN = ("lai", "vcmax", "veget", "temp_growth")
END = ("next_humrel", "next_qsurf", "store", "us", "carbon")


def first(site, column, params, seed, day):
    """Trace the inaugural 48 physical steps, then prescribe the first cohort.

    The result has the same unbatched Daily and label fields as a single step
    of daily_labels.simulate. The original clock-zero inlet has no annual reset.
    """
    cold.check_origin(column, day)

    def step(fast, air):
        return physics.half_hour(site, column.plant, fast, air, column.inundation, None, None, None, trace=True)

    fast, (forcing, ledger, detail) = jax.lax.scan(step, column.fast, cold.first_wind(day.air))
    _, x, e, w, t, _, _, _ = detail
    checkify.check(~jnp.any(x.assimilate), "cold plant assimilates before establishment")
    plant, c, obs = cold.establish(column.plant, seed, forcing, params, site.geometry)
    peaks = jax.tree.map(lambda x: jnp.max(jnp.abs(x)), ledger)
    summary = peaks._replace(
        heat_min=jnp.min(ledger.heat_min),
        water_available=jnp.sum(ledger.water_available),
        active_roots=ledger.active_roots[-1],
        runoff=jnp.sum(ledger.runoff),
        drainage=jnp.sum(ledger.drainage),
    )
    checkify.check(
        (summary.soil < 1e-8) & (summary.canopy < 1e-8) & (summary.evaporation < 1e-8) & (summary.energy < 1e-7),
        "cold water or energy imbalance",
    )
    daily = physics.Daily(
        obs,
        c,
        summary,
        fast.soil.soil.roots,
        fast.soil.soil.mc,
        fast.thermal.ptn[0, :, 1],
        column.inundation,
        day.end_clock,
    )
    end = physics.Column(fast, plant, column.inundation, day.end_clock)

    def inlet(first, ends):
        return jnp.concatenate((first[None], ends[:-1]))

    labels = dict(
        humrel=inlet(column.fast.humrel, w.humrel),
        qsurf=inlet(column.fast.qsurf, e.qsurf),
        growth=w.growth,
        stempdiag=t.next_state.stempdiag[:, 0],
        shumdiag=w.shumdiag,
        gpp=x.gpp,
        gsmean=x.gsmean,
        active=x.assimilate,
        transpir=e.transpir,
        wet=e.wet,
        bare=e.bare,
        temp_sol=e.temp_sol,
        next_humrel=fast.humrel,
        next_qsurf=fast.qsurf,
        store=fast.soil.store,
        us=fast.soil.soil.us,
        lai=column.plant.lai,
        vcmax=column.plant.vcmax,
        veget=column.plant.veget,
        temp_growth=column.plant.temp_growth,
        carbon=plant.carbon,
    )
    return end, (daily, labels)


def audit(fields, clock, start, after_one, end, seed):
    """Check the combined daily and label history, starting at clock zero."""
    daily_keys = (
        (set(physics.Daily._fields) - {"carbon", "ledger"})
        | {"carbon." + k for k in cc.CarbonDiagnostics._fields}
        | {"ledger." + k for k in physics.Ledger._fields}
    )
    label_keys = set((*HALF_HOUR, *PROFILES, *DAWN, *END))
    verify(set(fields) == daily_keys | label_keys, "cold label schema")
    n = len(clock)
    verify(int(start.clock) == 0 and n >= 2, "cold initial clock")
    np.testing.assert_array_equal(clock, 48 * np.arange(1, n + 1))
    np.testing.assert_array_equal(start.plant.carbon, np.zeros(21))
    verify(
        start.plant.lai == 0
        and start.plant.veget == 1
        and bool(start.plant.firstcall_season)
        and start.plant.height > 0,
        "cold initial plant",
    )
    seed = np.asarray(seed)
    verify(
        seed.shape == (21,)
        and np.isfinite(seed).all()
        and (seed >= 0).all()
        and seed[0] > cc.FLOOR
        and seed[3] > 0
        and seed[17] == 1
        and np.all(seed[12:17] == 0)
        and np.all(seed[18:] == 0),
        "cold first cohort",
    )
    for k in HALF_HOUR:
        verify(fields[k].shape == (n, 48), k)
    for k in (*DAWN, "next_humrel", "next_qsurf", "store"):
        verify(fields[k].shape == (n,), k)
    verify(fields["active"].dtype.kind == "b", "active label dtype")
    labels = daily_labels.validate(fields, clock, start)
    np.testing.assert_array_equal(fields["active"][0], False)
    np.testing.assert_array_equal(fields["gpp"][0], 0.0)
    verify(after_one.plant.lai > 0 and not bool(after_one.plant.firstcall_season), "first establishment")
    for k in DAWN:
        np.testing.assert_array_equal(fields[k][:2], [getattr(start.plant, k), getattr(after_one.plant, k)])

    for i, state in ((0, after_one), (-1, end)):
        np.testing.assert_array_equal(fields["carbon"][i], state.plant.carbon)
        np.testing.assert_array_equal(fields["next_humrel"][i], state.fast.humrel)
        np.testing.assert_array_equal(fields["next_qsurf"][i], state.fast.qsurf)
        np.testing.assert_array_equal(fields["store"][i], state.fast.soil.store)
        np.testing.assert_array_equal(fields["us"][i], state.fast.soil.soil.us)

    # The inherited cold ledger inserts the prescribed stock on day one only,
    # with ordinary carbon and physical closure gates on the remaining days.
    daily = {k: fields[k] for k in daily_keys}
    checks = bridge_cold_run.audit("physical", daily, after_one, end, float(seed[:12].sum()))
    return dict(**checks, **labels)
