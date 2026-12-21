"""Read-only audit of eight interrupted core29 fits after the sealed repeat summary.

The seed runner retains the entire update history but starts a new CPU timer.
Keep the interrupted prefixes outside the completed-run inventory.
"""

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path

from .network_receipts import BASE, PHYSICS, digest, validate

ARCHIVE = "seed_recovery_2ab14c12"
MANIFEST = "dc7f6bc94b76e4c93c5a6f55661e29e060978d02508cf079a53395d0d4d68d8a"
RUNS = "seed_d83a828f"
GRID = set(product(("m48", "m96", "attention", "timescale"), (43, 71)))
FIELDS = (
    "cpu",
    "physics",
    "precision",
    "backend",
    "source",
    "runtime",
    "variant",
    "network",
    "parameters",
    "mode",
    "task",
    "roster",
    "contract",
    "batch",
    "rate",
    "starting",
    "pretrained",
)


def sealed(folder):
    path = folder / "run.json"
    sig = digest(path)
    validate(
        not (folder / "failure.json").exists() and sig == json.loads((folder / "complete.json").read_bytes())["run"],
        f"unsealed report {folder}",
    )
    return json.loads(path.read_bytes()), sig


def check_prefix(archive, resumed, old, new, item):
    n = item["completed"]
    validate(
        old["completed"] == n == len(old["history"])
        and 0 < n < 730
        and new["completed"] == len(new["history"]) == 730
        and 730 - n == item["remaining"]
        and not old.get("resume")
        and new["resume"] == {"run": item["report"], "folder": str(archive), "step": n},
        "invalid resume boundary",
    )
    validate(
        all(old[k] == new[k] for k in FIELDS)
        and old["network"]["seed"] == item["seed"]
        and old["variant"] == item["family"]
        and old["cpu"] == item["cpu"]
        and old["task"] == item["task"] == "core29"
        and old["mode"] == "short"
        and old["physics"] == PHYSICS
        and old["backend"] == "cpu"
        and old["precision"] == "float64"
        and old["git"] == item["commit"]
        and old["starting"]["report"] == item["parent"],
        "changed setup or training parent",
    )
    validate(
        new["history"][:n] == old["history"] and all(row["step"] == j for j, row in enumerate(new["history"], 1)),
        "changed, duplicated or skipped updates",
    )
    files = {"run.json"}
    checkpoints = old["checkpoints"]
    validate(
        set(checkpoints) == {k for k in new["checkpoints"] if int(k) <= n}
        and checkpoints[str(n)]["sha"] == item["weights"]
        and checkpoints[str(n)]["optimizer_sha"] == item["adam"],
        "missing resume files",
    )
    for step, entry in checkpoints.items():
        validate(entry == new["checkpoints"][step], "checkpoint record changed")
        for kind, key, sha in (("weights", "file", "sha"), ("optimizer", "optimizer", "optimizer_sha")):
            filename = f"{kind}-{int(step):05d}.npz"
            validate(
                entry[key] == filename and digest(archive / filename) == digest(resumed / filename) == entry[sha],
                f"changed {kind} checkpoint",
            )
            files.add(filename)
    validate(
        files == {p.name for p in archive.iterdir()}
        and len(files) == item["files"]
        and sum((archive / f).stat().st_size for f in files) == item["bytes"],
        "unexpected interrupted archive",
    )
    validate(
        all(math.isfinite(r[k]) and r[k] > 0 for r in (old, new) for k in ("cpu_s", "wall_s", "peak_mib"))
        and all(old[k] == item[k] for k in ("cpu_s", "wall_s", "peak_mib")),
        "invalid process accounting",
    )
    return dict(
        family=item["family"],
        task=item["task"],
        seed=item["seed"],
        cpu=item["cpu"],
        prefix_steps=n,
        resumed_steps=730 - n,
        total_steps=730,
        checkpoint_pairs=len(checkpoints),
        prefix_cpu_s=old["cpu_s"],
        resumed_cpu_s=new["cpu_s"],
        joint_cpu_s=old["cpu_s"] + new["cpu_s"],
        prefix_wall_s=old["wall_s"],
        resumed_wall_s=new["wall_s"],
        peak_mib=max(old["peak_mib"], new["peak_mib"]),
        prefix_files=len(files),
        prefix_bytes=int(item["bytes"]),
        prefix_commit=old["git"],
        resumed_commit=new["git"],
        pre_report=item["parent"],
        prefix_report=item["report"],
        boundary_weights=item["weights"],
        boundary_adam=item["adam"],
    )


def audit(base):
    manifest = base / ARCHIVE / "manifest.json"
    validate(digest(manifest) == MANIFEST, "unexpected interruption manifest")
    items = json.loads(manifest.read_bytes())
    validate(
        len(items) == len(GRID) and {(x["family"], x["seed"]) for x in items} == GRID,
        "wrong 29-site restart grid",
    )
    summary, _ = sealed(base / RUNS / "summary")
    validate(summary["scope"] == "all", "complete repeat comparison required")
    rows = []
    for item in items:
        family, seed = item["family"], str(item["seed"])
        archive = base / ARCHIVE / family / seed / "short"
        resumed = base / RUNS / family / "fit" / "core29" / seed / "short"
        validate(
            archive == Path(item["archived"])
            and resumed == Path(item["original"])
            and digest(archive / "run.json") == item["report"],
            "wrong archived training report",
        )
        old = json.loads((archive / "run.json").read_bytes())
        new, ident = sealed(resumed)
        validate(
            summary["proof"][str(resumed)] == ident
            and summary["proof"][str(resumed.parent / "pre")] == item["parent"]
            and digest(resumed.parent / "pre" / "run.json") == item["parent"],
            "restart differs from sealed repeat summary",
        )
        rows.append(dict(**check_prefix(archive, resumed, old, new, item), resumed_report=ident))
    validate(len({r[k] for r in rows for k in ("prefix_report", "resumed_report")}) == 2 * len(rows), "duplicate run")
    return rows


def run(root, output):
    rows = audit(root.resolve() / BASE)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(digest(output), "additional recorded CPU seconds", math.fsum(r["prefix_cpu_s"] for r in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    run(args.root, args.output)
