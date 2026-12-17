"""Check the timing information in six-hourly rain and archived daily root uptake."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from .canopy_cost import capture, prepare
from .paired_cost import pin
from .water_interface import archived_year, expanded, from_archive, photo, score


def only_second(roots):
    """A single positive weight may round to one ULP below unity."""
    import numpy as np

    active = np.asarray(roots) > 0
    return active[..., 1] & (active.sum(axis=-1) == 1)


def rain_slots(rain, spread):
    """readdim2.f90:1646–1651. Rain rates in kg/m²/s, output in mm per half-hour."""
    import numpy as np

    rain = np.asarray(rain)
    if rain.ndim != 2 or rain.shape[1] != 4 or np.any(rain < 0) or not np.isfinite(rain).all() or spread not in (6, 12):
        raise ValueError("invalid six-hour rain or spreading interval")
    return (rain[:, :, None] * (21600 / spread) * (np.arange(12) < spread)).reshape(-1, 48)


def allocate(weights, mass):
    """Distribute known coefficient sum across 47 interior slots, saturating at 1.

    This is a controlled timing intervention. It makes no prediction of daily
    water and is not the physical soil solver. Zero-weight slots share excess.
    """
    import numpy as np

    w = np.asarray(weights, dtype=float)
    m = np.asarray(mass, dtype=float)
    if w.ndim != 2 or w.shape[1] != 47 or m.shape != (len(w),):
        raise ValueError("expected 47 interior slots and one total per day")
    if not np.isfinite(w).all() or np.any(w < 0) or not np.all((m >= -1e-8) & (m <= 47 + 1e-8)):
        raise ValueError("incompatible daily water or negative weights")
    m = np.clip(m, 0.0, 47.0)
    active = w > 0
    solution = np.zeros_like(w)
    for _ in range(48):
        residual = np.maximum(0.0, m - solution.sum(1))
        normalizer = w.sum(1)
        fraction = np.divide(w, normalizer[:, None], out=np.zeros_like(w), where=normalizer[:, None] > 0)
        # After the positive slots are filled, spread any remainder equally.
        fallback = (normalizer == 0) & (residual > 0)
        slots = solution[fallback] == 0
        fraction[fallback] = slots / np.maximum(1, slots.sum(1, keepdims=True))
        guess = fraction * residual[:, None]
        over = guess > 1.0
        if not over.any():
            solution += guess
            break
        solution[over] = 1.0
        active = active & ~over
        w = np.where(active, w, 0.0)
    np.testing.assert_allclose(solution.sum(1), m, atol=1e-9, rtol=0.0)
    return solution


def scenarios(rain, entry, mean):
    """Synthetic timing only. The slow daily vegstress proxy and humrel endpoints differ.

    Treat the given mean as if it averaged hydrology writes for this diagnostic.
    Never interpret it as a measurement of mean C3 supply. See ROOT_TRANSFER.md.
    """
    import numpy as np

    mass = 48 * mean - entry[1:]
    source = rain_slots(rain, 6)
    six = rain_slots(rain, 12)
    # Two six-hour records displaced by half a day, same amount and slot histogram.
    profiles = {"flat": np.ones_like(source), "pulse": source, "shift": np.roll(source, 24, axis=1), "block": six}
    result = {k: np.column_stack((entry[:-1], allocate(a[:, :-1], mass))) for k, a in profiles.items()}
    np.testing.assert_allclose(np.sort(result["pulse"], axis=1), np.sort(result["shift"], axis=1), atol=1e-10, rtol=0)
    return result


def inspect_archive(root, loaded):
    import numpy as np

    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

    from .audit_v6 import DIFF, require

    site, row, c, z, d = loaded
    path = resolve_paper_landpoint_reference(root, site).used_run_def
    deck = {
        k.strip().lower(): v.strip().lower()
        for x in path.read_text().splitlines()
        if "=" in x and not x.strip().startswith("#")
        for k, v in [x.split("=", 1)]
    }
    for k, expected in (
        ("dyn_nroot_larix", "true"),
        ("tides", "false"),
        ("read_tide", "true"),
        ("peat_hydro", "true"),
        ("new_watstress", "false"),
    ):
        require(deck[k] == expected, k)
    require(c["native_forcing"]["precipitation_spread_steps"] == 6, "rain clock")
    static = {
        a["name"]: z["landpoint_static"][a["start"] : a["stop"]]
        for a in c["static_conditions"]["landpoint_static_leaves"]
    }
    require(static["pref_soil_veg"][13] == 4 and static["soiltile"][3] == 1, "PFT14 soil tile")

    def leaf(key):
        (a,) = [x for x in c["state_leaves"] if x["key"] == key]
        return z["state_trajectory"][:, a["start"] : a["stop"]].reshape(-1, *a["shape"])

    water = leaf(DIFF + ".humrel")[:, 0, 1]
    roots = d["nroot"][1:]
    # Rebased day zero in v6 is a missing placeholder. Check only real end states.
    np.testing.assert_allclose(roots.sum(1), 1.0, atol=1e-12, rtol=0)
    require((roots >= 0).all() and (roots[:, 0] == 0).all(), "root profile")
    require(not np.any((roots[:-1] == 0) & (roots[1:] > 0)), "unexpected layer reactivation")
    uptake = leaf("hydrol_previous_step_state.us")[1:, 0, 1, 3, :]
    np.testing.assert_allclose(uptake.sum(1), water[1:], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(uptake[roots == 0], 0.0)
    np.testing.assert_array_equal(leaf("hydrol_previous_step_state.wt_ab_tide")[1:], 0.0)
    return water, roots, z["forcing_native"][:, 1:, 5], float(static["hydrol_zz_mm"][1])


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import EDGES, require, write_csv

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "runtime")
    frames, _, _, _, sha = capture(args.root)
    template = prepare(frames)
    calc = jax.jit(jax.vmap(photo, in_axes=(0, 0, None)))
    records, sources, summaries = [], [], []
    start_time = perf_counter()
    sample = ((1, 1990), (2, 1963), (1, 1989), (1, 1991), (2, 1962), (2, 1964))
    if args.other_years:
        sample = [(1, j) for j in range(1962, 2005) if j not in (1989, 1990, 1991)]
    for index, year in sample:
        loaded = archived_year(args.root, args.archive, index, year)
        water, roots, rain, depth = inspect_archive(args.root, loaded)
        env, _, variants, pair, gpp, info = from_archive(args.root, loaded, frames, include_phase=False)
        mean = variants["daily"][:, 0]
        t0 = perf_counter()
        # Never silently clip an infeasible archived pair. Retain the baseline
        # in every arm for these days and report their identity and deficit.
        interior = 48 * mean - water[1:]
        bad = (interior < -1e-8) | (interior > 47 + 1e-8)
        info["incompatible"] = [dict(day=int(i + 1), mass=interior[i], actual=gpp[i]) for i in np.flatnonzero(bad)]
        paths = scenarios(rain, water, np.where(bad, 0.5, mean))
        for a in paths.values():
            a[bad] = mean[bad, None]
        info.update(depth_mm=depth, timing_s=perf_counter() - t0)
        sources.append(info)
        counts = (roots > 0).sum(1)
        single = only_second(roots)
        # Pre-specified diagnostic for the other training years. Do not use
        # day-end roots or a rebased year-start placeholder to trigger it.
        shallow_start = np.r_[False, single[:-1]]
        last_layer = np.where(counts == 1, 1 + np.argmax(roots, axis=1), 0)
        info.update(last_layer=int(last_layer[-1]), days_shallow_at_entry=int(shallow_start.sum()))
        pulses = (water[:-1] == 0) & (water[1:] == 0) & (gpp > 0)
        rain_mm = rain * 21600
        predictions = {}
        selected = {"daily": variants["daily"], **paths}
        if args.other_years:
            selected = {k: selected[k] for k in ("daily", "flat", "block")}
        for name, values in selected.items():
            inputs = expanded(env, values)
            t0 = perf_counter()
            parts = []
            for start in range(0, 365, 16):
                ix = np.minimum(start + np.arange(16), 364)
                parts.append(np.asarray(calc(pair[ix], {k: v[ix] for k, v in inputs.items()}, template)))
            y = np.concatenate(parts)[:365]
            seconds = perf_counter() - t0
            require(np.isfinite(y).all(), name)
            predictions[name] = y
            summaries.append(
                dict(
                    site=info["site"],
                    year=year,
                    case=name,
                    seconds=seconds,
                    single_days=int(single.sum()),
                    zero_ends=int(pulses.sum()),
                    zero_ends_gpp_pct=100 * gpp[pulses].sum() / gpp.sum(),
                    zero_ends_abs=float(abs(y[pulses] - gpp[pulses]).sum()),
                    **score(y, gpp, EDGES),
                )
            )
        # Selecting daily outputs is exact for this fixed-state comparison only.
        by_month = np.repeat(shallow_start[EDGES[:-1]], np.diff(EDGES))
        for name, otherwise, selector in (
            ("conditional", "daily", shallow_start),
            ("conditional_flat", "flat", shallow_start),
            ("month_start", "daily", by_month),
        ):
            y = np.where(selector, predictions["block"], predictions[otherwise])
            predictions[name] = y
            summaries.append(
                dict(
                    site=info["site"],
                    year=year,
                    case=name,
                    seconds=None,
                    single_days=int(single.sum()),
                    zero_ends=int(pulses.sum()),
                    zero_ends_gpp_pct=100 * gpp[pulses].sum() / gpp.sum(),
                    zero_ends_abs=float(abs(y[pulses] - gpp[pulses]).sum()),
                    **score(y, gpp, EDGES),
                )
            )
        for i in range(365):
            records.append(
                dict(
                    site=info["site"],
                    year=year,
                    day=i + 1,
                    incompatible=int(bad[i]),
                    water=mean[i],
                    entry=water[i],
                    end=water[i + 1],
                    count=counts[i],
                    top_weight=roots[i, 1],
                    only_layer=last_layer[i],
                    shallow_entry=int(shallow_start[i]),
                    actual=gpp[i],
                    **{f"rain{j}": r for j, r in enumerate(rain_mm[i])},
                    **{k: v[i] for k, v in predictions.items()},
                )
            )
        print(
            index,
            year,
            int(single.sum()),
            int(pulses.sum()),
            [round(float(r["absolute_pct"]), 3) for r in summaries[-len(predictions) :]],
            flush=True,
        )
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "days.csv", records)
    write_csv(args.output / "summary.csv", summaries)
    meta = dict(
        sources=sources,
        sha256=sha,
        cpu=args.cpu,
        command=sys.argv,
        python=sys.executable,
        jax=jax.__version__,
        numpy=np.__version__,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        wall_s=perf_counter() - start_time,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument(
        "--other-years", action="store_true", help="Other 40 complete 109 training years after the pilot"
    )
    run(parser.parse_args())
