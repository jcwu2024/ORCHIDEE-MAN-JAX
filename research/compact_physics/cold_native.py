"""Diagnose D6 thermal and hydrological states on the full model, independently of the compact exit."""

import numpy as np

from research.monthly_coarse_graining import expand_cold, multisoil_input
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, sand_native
from .evidence import D6, Frozen


def first(mask, start):
    return start + int(np.argmax(mask)) if mask.any() else None


def run(args, record):
    verify(D6, "D6 only")
    case = Frozen(args.root, expand_cold.SITE)
    verify(case.ref["runtime"] == record["runtime"] and case.ref["physics"] == record["physics"], "runtime")
    event = case.read("cold")["event"]
    _, weather, _, _ = multisoil_input.load(case.paths["input"], case.site, last=1965, digest=case.pins["input"])
    native = case.full()
    fields, days, check = sand_native.capture(args.root, case, 1962, 2, 29, weather, native.days, thermal=True)
    pin = store.saved(args.output / "1962.npz", dict(**fields, daily_control=days))
    start = check["source_clock"][0]
    i = event["clock"] - start
    temps, ice, depth = fields["temperature"], fields["frozen"], fields["snowdz"]
    verify(temps.shape == (1344, 32) and ice.shape == (1344, 11) and (0 <= i < len(temps)), "native window")
    verify(np.all((0 <= ice) & (ice <= 1)) and (depth >= 0).all(), "phase bounds")
    low, frozen = temps.min(1), ice.max(1)
    record.update(
        site=case.site,
        mode="diagnostic_only",
        identity=case.identity,
        deck=case.deck_record,
        pins=case.pins,
        reference=str(case.parent),
        checks=check,
        file=pin,
        compact_exit=event,
        at_exit=dict(
            temperature_K=temps[i, :2].tolist(),
            hydro_frozen_max=float(frozen[i]),
            surface_K=float(fields["surface"][i]),
            snow_depth=float(depth[i].sum()),
        ),
        window=dict(
            minimum_K=float(low.min()),
            cold_steps=int((low <= event["threshold_K"]).sum()),
            first_thermal=first(low <= event["threshold_K"], start),
            first_hydro=first(frozen > 0, start),
            max_frozen=float(frozen.max()),
            frozen_steps=int((frozen > 0).sum()),
            maximum_snow_depth=float(depth.sum(1).max()),
        ),
    )
    verify(check["passed"], "native instrumented control exceeded the ten-field limit")


if __name__ == "__main__":
    experiment.execute(run)
