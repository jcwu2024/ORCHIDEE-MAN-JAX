"""Prepare a compact, reusable baseline for local PFT14 inversions. No candidate runs."""

import argparse
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .paired_cost import pin


def run(args):
    tic = time.perf_counter()
    pin(args.cpu)
    import numpy as np

    from .audit_v6 import V6
    from .feedback import load_pair

    verify(1962 <= args.start <= args.end <= 2004, "whole training years only")
    site = args.site
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    sources = []
    daily = []
    states = []
    targets = []
    params = None
    for year in range(args.start, args.end + 1):
        print(site, year, round(time.process_time(), 2), flush=True)
        _, window, vc = load_pair(args.root, args.archive, "baseline", window=(site, year, year, 1))
        p = np.r_[window.params, vc]
        r = window.reference
        state = window.states
        if sources:
            np.testing.assert_array_equal(state[0], states[-1][-1])
            np.testing.assert_array_equal(p, params)
            verify(window.sources[0]["preceding_checkpoint_sha256"] == sources[-1]["checkpoint_sha256"], "restart")
        else:
            params = p
        sources.extend(window.sources)
        rel = state[:-1, 13:17] / 730.0
        eff = np.clip(np.minimum(0.3 + 0.7 * rel / 0.03, 1 - 0.7 * (rel - 0.5) / 0.5), 0.3, 1.0)
        factor = np.sum(eff * state[:-1, 17:], axis=1)
        daily.append(np.column_stack((window.forcing, state[:-1, 0] * 0.0153, factor)))
        states.append(state)
        targets.append(np.column_stack([r[k] for k in ("agb", "bgb", "npp", "maintenance", "growth")]))
    drivers = np.concatenate(daily)
    initial = states[0][0]
    # Only these fields are available to the inverse solver. No intermediate restarts.
    np.savez_compressed(dest / "inputs.npz", initial=initial, params=params, drivers=drivers)
    np.savez_compressed(
        dest / "checks.npz",
        reference=np.concatenate(targets),
        entries=np.stack([s[0] for s in states]),
        ends=np.stack([s[-1] for s in states]),
    )
    meta = dict(
        site=site,
        start=args.start,
        end=args.end,
        params=params.tolist(),
        baseline=V6,
        sources=sources,
        command=sys.argv,
        python=sys.executable,
        source=sha(Path(__file__).read_bytes()),
        inputs=sha((dest / "inputs.npz").read_bytes()),
        checks=sha((dest / "checks.npz").read_bytes()),
        cpu_s=time.process_time(),
        wall_s=time.perf_counter() - tic,
    )
    (dest / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")
    print("complete", site, params, meta["cpu_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--site", required=True)
    cli.add_argument("--start", type=int, default=1962)
    cli.add_argument("--end", type=int, default=2004)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
