"""Make a fixed, complete live comparison from matched fits without seeing validation results."""

import argparse
import json
from pathlib import Path

from .delivery_capture import sha, verify
from .score_horizon import checkpoints


def plan(folder, arm, *, first_seed=False):
    """The first seed is prespecified for the more expensive parameter perturbations."""
    data = (folder / "run.json").read_bytes()
    info = json.loads(data)
    verify(info["arm"] == arm and info["seeds"] == [17, 41, 83], "matched architecture and seed set")
    verify(info["fit_days"] == [84, 7] and info["block_days"] == 7, "training days")
    verify(info["daily"] == 400 and info["updates"] == 360 and info["budget_cpu_s"] == 12, "fixed schedule")
    rows = []
    selected = dict(info, seeds=[17]) if first_seed else info
    for name, digest, seed, stage, _ in checkpoints(folder, selected):
        if stage != "final":
            continue
        path = (folder / (name + ".npz")).resolve(strict=True)
        verify(sha(path.read_bytes()) == digest, name)
        rows.append(dict(name=name, seed=seed, weights=str(path), weights_sha=digest))
    verify(len(rows) == (3 if first_seed else 9), "missing final checkpoint")
    if first_seed:
        # The other two seeds can still be running. Archive the exact fit
        # receipt used here, then match these digests to the finished fit.
        return dict(
            fit_snapshot_sha256=sha(data), fit_snapshot=data.decode("utf8"), fit=str(folder.resolve()), trials=rows
        )
    return dict(fit_sha256=sha(data), fit=str(folder.resolve()), trials=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matched", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm", choices=("feedback", "direct"), required=True)
    p.add_argument("--first-seed", action="store_true")
    args = p.parse_args()
    out = plan(args.matched / args.arm, args.arm, first_seed=args.first_seed)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
