"""Inlet humrel sensitivity of the instantaneous GPP flux, on Compact only.

Hold every other interval input fixed. Never inject the other trajectory's
state. Differentiate only the active branch at the observed point.
"""

from unittest.mock import patch

import numpy as np

from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining import compact_run, multisoil_input
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment
from .evidence import D6, Frozen
from .sand import SITE


def run(args, record):
    import jax
    import jax.numpy as jnp

    from research.monthly_coarse_graining import compact_model as model

    verify(not D6, "D5 only")
    case = Frozen(args.root, SITE)
    verify(case.ref["runtime"] == record["runtime"] and case.ref["physics"] == record["physics"], "runtime")
    start, weather, _, _ = multisoil_input.load(case.paths["input"], SITE, last=1975, digest=case.pins["input"])
    physical.check_texture(start["site"], 1)
    pair = case.read("pairs")
    baseline, _, daily, snapshots = physical.load(
        case.parent / "physical-02", SITE, case.pins["input"], pin=pair["physical"]
    )
    state = package.rebuild(snapshots["1973"])["column"]
    offset = 13 * 365
    block = compact_run.interval(weather, int(state.clock), offset, 18)
    original = model.half_hour

    def observe(site, plant, old, air, inundation, p, norm, row, *, trace):
        new, (forcing, ledger, _) = original(site, plant, old, air, inundation, p, norm, row)
        verify(trace and p is None and norm is None, "physical diagnostic only")

        def gpp(h):
            return model.exchange_step(site, plant, old._replace(humrel=h), air, inundation)[1].gpp

        value, slope = jax.jvp(gpp, (old.humrel,), (jnp.ones_like(old.humrel),))
        return new, (forcing, ledger, dict(gpp=value, slope=slope, inlet=old.humrel))

    def forward(site, initial, params, days):
        return model.integrate(site, initial, params, days, trace=True)

    inputs = jax.device_put((start["site"], state, start["params"], block))
    with patch.object(model, "half_hour", observe):
        exe, _ = compact_run.compile_checked(forward, *inputs)
        (end, (rows, sensitivity)), _ = compact_run.execute(exe, *inputs)
    fields = package.flatten(jax.device_get(rows))
    store.equal(fields, {k: v[offset : offset + 18] for k, v in daily.items()})
    checks = compact_run.audit(fields, state, jax.device_get(end), 0, 1974)
    arrays = jax.device_get(sensitivity)
    np.testing.assert_allclose(arrays["gpp"].sum(1), fields["obs"][:, 0], rtol=1e-13, atol=1e-13)
    record.update(
        site=SITE,
        mode="diagnostic_only",
        identity=case.identity,
        deck=case.deck_record,
        pins=case.pins,
        physical=pair["physical"],
        annual=baseline["files"]["1973"],
        daily_exact=len(fields),
        checks=checks,
        file=store.saved(args.output / "slope.npz", arrays),
    )


if __name__ == "__main__":
    experiment.execute(run)
