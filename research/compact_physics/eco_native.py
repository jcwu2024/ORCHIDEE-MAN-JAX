"""Full JAX local probe. The ordinary compiled day transition, no decoder or weights."""

import json
from functools import partial

import numpy as np

from jax_orchidee.driver import orchestration as d
from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference
from research.monthly_coarse_graining import hybrid_block, hybrid_run, native_return
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import verify

from . import eco_case as ec
from . import eco_local, experiment, sand_native
from .evidence import audit


def opening(root, row, case):
    folder = case.paths["native"] / "1961"
    meta = json.loads(audit.checked(folder / "year.json", case.ref["years"]["1961"]))
    verify(audit.checked(folder / "used_run.def", meta["deck_sha256"]) == case.deck, "native deck")
    cfg = root / "configs/orchidee_man_250919.yaml"
    ctx = d.prepare_paper_1961_driver_context(
        cfg,
        year=1961,
        used_run_def_path=folder / "used_run.def",
        reference_run_dir=resolve_paper_landpoint_reference(root, case.site).output_dir,
    )
    ctx = d._paper_native_initialization_context(ctx, year=1961)
    params = native_return.effective(ctx, row["params"], row["fixed_arjv"])
    verify(params == meta["before"] == meta["after"], "compiled input parameters")
    verify(meta["first_sha"] == row["files"]["native_day1"]["sha256"], "day one pin")
    state = pairs.checkpoint(folder, "day1", meta["first_sha"], 48, 47, row["usda"])
    verify(state.source_clock_runtime.binding == d._source_clock_setup(ctx).binding, "source binding")
    return cfg, ctx, state, meta


def native(root, row, case, start, days, record, restart):
    # Only the clock and provenance are matched. Never open any Compact state here.
    year = 1961 if restart is None else 1962
    if year == 1961:
        cfg, ctx, state, meta = opening(root, row, case)
    else:
        cfg, ctx, state, meta, _ = sand_native.boundary(root, case, year)
        record.update(opening_source=meta["first_sha"], year_pin=case.ref["years"][str(year)])
    params = native_return.effective(ctx, row["params"], row["fixed_arjv"])
    verify(params == meta["before"] == meta["after"], "bound parameters")
    n = len(days.end_clock)
    data, options = hybrid_block.admit(cfg, ctx, state, year, n)
    record["exchange_keys"] = sorted(data.exchange.trans_co2)
    verify(
        "vcmax25" not in data.exchange.trans_co2 and float(data.exchange.trans_co2["arjv"]) == row["fixed_arjv"],
        "DIFFUCO",
    )
    np.testing.assert_array_equal(data.met, days.met)
    for k, values in days.air._asdict().items():
        np.testing.assert_array_equal(np.asarray(getattr(data.forcing, k)).reshape(n, 48), values)
    np.testing.assert_array_equal(np.asarray(data.forcing.source_clock.istp).reshape(n, 48)[:, -1], days.end_clock)
    np.testing.assert_array_equal(data.forcing.precip_snow, 0)
    record.update(weather_fields=list(days.air._fields), native_parameters=params)
    predict = hybrid_block.evaluator(cfg, options, readout=hybrid_run.daily)

    def forward(q, inputs):
        end, obs = predict(None, q, None, inputs)
        return obs, end.source_clock_runtime.last_applied_istp

    return forward, (data,), case.full().days


if __name__ == "__main__":
    experiment.execute(partial(eco_local.run, engine="full_jax"), cases=ec.CASES, restart_trace=True)
