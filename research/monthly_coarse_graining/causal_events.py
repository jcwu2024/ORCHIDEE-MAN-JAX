"""Retrospective soil resets on transition dates versus equal-count calendar controls."""

import argparse
import json
import sys
import time
from pathlib import Path

from .paired_cost import pin


def transitions(mask):
    """Input indexed from end of day 1. A reset after day d affects d+1 onward."""
    return tuple(d for d in range(2, len(mask)) if mask[d - 1] != mask[d - 2])


def calendar(count, days=365):
    if not 0 <= count <= days - 2:
        raise ValueError("number of resets")
    return tuple(1 + round(i * (days - 1) / (count + 1)) for i in range(1, count + 1))


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import EDGES, write_csv
    from .canopy_cost import capture, prepare
    from .causal_audit import pack
    from .causal_data import from_v6, prepare_year
    from .causal_water import Soil, column, make_month
    from .delivery_capture import sha, verify
    from .memory_swap import H, weights

    start = time.perf_counter()
    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "runtime")
    raw = (args.transfer / "run.json").read_bytes()
    cal = json.loads(raw)
    coeff = tuple(map(np.array, cal["coefficients"]))
    frames, _, _, _, source = capture(args.root)
    verify(source == cal["template"], "C3 template")
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    _, dz, zz, _, _, _, _, _, initial = from_v6(args, 1, 1962)
    verify(initial == cal["inputs"][0], "same fitting window")
    w = weights(dz)
    month = jax.jit(make_month(column(dz, zz), template, w))
    rows, sources = [], []
    args.output.mkdir(parents=True, exist_ok=False)
    for year in (1962, 1963, 1964, 1990, *range(1967, 2003, 5)):
        met, dy, zy, initial, p, climate, d, mc, entry = from_v6(args, 1, year)
        sources.append(entry)
        np.testing.assert_array_equal(dz, dy)
        np.testing.assert_array_equal(zz, zy)
        # Only the intervention path uses archived end-of-day uptake after day 1.
        _, _, _, second, _, _, state = prepare_year(args, 1, year)
        verify(second["shard_sha256"] == entry["shard"], "restart shard")
        us = state(H + ".us")[:, 0, 1, 3]
        np.testing.assert_array_equal(initial.soil.us, us[1])
        mask = (d["nroot"][1:] > 0) @ (2 ** np.arange(11))
        verify(not ((mask[1:] & ~mask[:-1]) != 0).any(), "reopening")
        edges = np.maximum(EDGES[:-1] - 1, 0)
        cache = {}

        def simulate(resets):
            if resets in cache:
                return cache[resets]
            current = initial
            records = []
            boundaries = sorted(set([1, *EDGES[1:].tolist(), *resets]))
            for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
                if a in resets:
                    current = current._replace(soil=Soil(mc[a], d["nroot"][a], us[a]))
                current, out = jax.device_get(
                    month(current, p, climate, coeff, pack(met[a:b]), int(b - a), np.array([0.0, 0.0, np.inf]))
                )
                verify(all(np.isfinite(v).all() for v in jax.tree.leaves(out)), "finite")
                verify(
                    abs(out["residual"]).max() < 1e-8 and abs(out["frames"][:, :, 7]).max() < 1e-8,
                    "within-segment balance",
                )
                daymask = (out["roots"] > 0) @ (2 ** np.arange(11))
                records.append(
                    np.column_stack((out["frames"][:, :, 0].sum(1), out["npp"], daymask, out["mass"]))[: b - a]
                )
            values = np.concatenate(records)
            verify(len(values) == 364, "clock")
            gpp, npp, predicted, agb, bgb = values.T
            changes = transitions(np.r_[mask[0], predicted])
            target = d["GPP"][1:]
            metrics = dict(
                year=year,
                resets=len(resets),
                dates=" ".join(map(str, resets)),
                monthly_pct=100 * abs(np.add.reduceat(gpp - target, edges)).sum() / target.sum(),
                npp_abs=abs(np.add.reduceat(npp - d["NPP"][1:], edges)).sum(),
                mask_days=int((predicted != mask[1:]).sum()),
                zero_days=int(((gpp == 0) != (target == 0)).sum()),
                agb_error=agb[-1] - d["AGB"][-1],
                bgb_error=bgb[-1] - d["BGB"][-1],
            )
            cache[resets] = (changes, metrics)
            return cache[resets]

        predicted, baseline = simulate(())
        observed = transitions(mask)
        for label, dates in (
            ("free", ()),
            ("observed", observed),
            ("regular", calendar(len(observed))),
            ("predicted", predicted),
            ("scheduled", calendar(len(predicted))),
        ):
            rows.append(dict(mode=label, **simulate(dates)[1]))
        print(year, len(cache), round(baseline["monthly_pct"], 2), round(time.process_time(), 2), flush=True)
    write_csv(args.output / "cases.csv", rows)
    report = dict(
        command=sys.argv,
        transfer=sha(raw),
        source=sha(Path(__file__).read_bytes()),
        seconds=time.perf_counter() - start,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        inputs=sources,
        python=sys.executable,
        jax=jax.__version__,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "transfer", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
