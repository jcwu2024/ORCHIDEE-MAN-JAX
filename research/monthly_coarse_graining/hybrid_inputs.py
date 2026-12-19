"""Export a minimal local run bundle from a vetted research restart and a fitted checkpoint.

Only this exporter looks up the historical run and optimizer receipts. The runner
opens the exported bundle, project configuration and ordinary physical inputs.
Pickle restart files must be from a trusted local source.
"""

import argparse
import json
from pathlib import Path

from .coupled_horizon import initial_inputs, restore_weights
from .delivery_capture import sha, verify
from .fit_water import identity
from .memory_inputs import runtime


def checked(path, digest):
    blob = path.read_bytes()
    verify(sha(blob) == digest, "changed " + path.name)
    return blob


def export(args):
    _, ident = runtime(args)
    _, receipt, deck, origin = initial_inputs(args.root, args.site, ident)
    info = identity(args)
    payload = {
        "start.pkl": checked(Path(origin["restart"]), receipt["checkpoint_sha256"]),
        "used_run.def": deck,
    }
    manifest = dict(
        format=1,
        site_code=args.site,
        start=receipt,
        package=ident["source_sha256"],
        physics=info["physics"],
        deck=sha(deck),
        config=sha((args.root / "configs/orchidee_man_250919.yaml").read_bytes()),
        mode="control",
        name=args.name,
    )
    lineage = dict(**info, **origin, exporter=sha(Path(__file__).read_bytes()))
    if args.fit is not None:
        raw = (args.fit / "run.json").read_bytes()
        fit = json.loads(raw)
        row = fit["trials"][args.name]
        mode, seed = args.name.split("_")[0], row["seed"]
        verify(mode in ("direct", "feedback") and args.name == f"{mode}_{seed}_{row['group']}", "architecture")
        verify(fit.get("arm", mode) == mode and fit["physics"] == info["physics"], "training physics")
        verify(not row["failed_at"] and row["updates"] == fit["updates"] > 0, "incomplete trial")
        weights = args.fit / (args.name + ".npz")
        restore_weights(weights, row["final"], mode == "feedback", seed=seed)
        payload["weights.npz"] = checked(weights, row["final"])
        manifest.update(mode=mode, seed=seed, weights=row["final"])
        lineage.update(fit=str(args.fit.resolve()), fit_sha256=sha(raw))
    else:
        verify(args.name == "control", "missing weights")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, blob in payload.items():
        (args.output / name).write_bytes(blob)
    for name, row in (("manifest", manifest), ("origin", lineage)):
        (args.output / f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf8")
    print("bundle", args.output, sha((args.output / "manifest.json").read_bytes()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--site", choices=("109", "359"), required=True)
    parser.add_argument("--name", default="control")
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--cpu", type=int, default=2)
    export(parser.parse_args())
