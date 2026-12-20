"""Count each sealed computation once. No model imports or forecast scoring."""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

BASE = Path("outputs/research/monthly_coarse_graining")
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
FOLDERS = (
    "window29_3ab85a80",
    "scale_base_a58df547",
    "capacity_8d512934",
    "architecture_526334f9",
    "network_comparison_2add5858",
)


def validate(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(base, folder):
    path = folder / "run.json"
    marker = folder / "complete.json"
    raw = path.read_bytes()
    key = hashlib.sha256(raw).hexdigest()
    validate(
        json.loads(marker.read_bytes())["run"] == key and not (folder / "failure.json").exists(), f"unsealed {folder}"
    )
    r = json.loads(raw)
    ident = r.get("identity", r)
    validate(
        ident["physics"] == PHYSICS and ident["precision"] == "float64" and ident["backend"] == "cpu",
        f"platform {folder}",
    )
    actual = ident["command"]
    validate(Path(actual[actual.index("--output") + 1]).resolve() == folder.resolve(), "different run folder")
    validate(int(actual[actual.index("--cpu") + 1]) == ident["cpu"], "different CPU binding")
    times = {k: r[k] for k in ("cpu_s", "wall_s", "peak_mib")}
    validate(all(math.isfinite(v) and v > 0 for v in times.values()), "missing timing")
    end = marker.stat().st_mtime
    return dict(
        stage=folder.relative_to(base).as_posix(),
        module=Path(actual[0]).stem,
        commit=ident["git"],
        cpu=ident["cpu"],
        **times,
        updates=r.get("completed"),
        report=key,
        completed_utc=datetime.fromtimestamp(end, timezone.utc).isoformat(timespec="seconds"),
        estimated_start_s=end - times["wall_s"],
        end_s=end,
    )


def inventory(base, name):
    home = base / name
    validate(home.is_dir() and home.resolve().parent == base.resolve(), "unexpected evidence root")
    files = sorted(path for path in home.rglob("*") if path.is_file())
    folders = {p.parent for p in files if p.name == "run.json"}
    complete = {p.parent for p in files if p.name == "complete.json"}
    failure = {p.parent for p in files if p.name == "failure.json"}
    validate(folders == complete and not failure and folders, f"unresolved or incomplete process under {home}")
    rows = [receipt(base, d) for d in sorted(folders)]
    stats = dict(
        files=len(files),
        bytes=sum(p.stat().st_size for p in files),
        processes=len(rows),
        cpu_s=sum(r["cpu_s"] for r in rows),
        wall_s_sum=sum(r["wall_s"] for r in rows),
        peak_mib=max(r["peak_mib"] for r in rows),
    )
    return rows, stats


def collect(base, scope):
    validate(scope in ("window", "all"), "unknown group")
    rows = []
    stats = {}
    for folder in FOLDERS[:1] if scope == "window" else FOLDERS:
        group, stats[folder] = inventory(base, folder)
        rows.extend(group)
    validate(len({r["report"] for r in rows}) == len(rows), "duplicate receipt")
    low = min(r["estimated_start_s"] for r in rows)
    high = max(r["end_s"] for r in rows)
    totals = dict(
        files=sum(x["files"] for x in stats.values()),
        bytes=sum(x["bytes"] for x in stats.values()),
        processes=len(rows),
        cpu_s=sum(r["cpu_s"] for r in rows),
        wall_s_sum=sum(r["wall_s"] for r in rows),
        peak_mib=max(r["peak_mib"] for r in rows),
        approx_span_s=high - low,
        start_utc=datetime.fromtimestamp(low, timezone.utc).isoformat(timespec="seconds"),
        end_utc=datetime.fromtimestamp(high, timezone.utc).isoformat(timespec="seconds"),
    )
    for r in rows:
        del r["estimated_start_s"], r["end_s"]
    return rows, dict(
        scope=scope,
        physics=PHYSICS,
        source=digest(Path(__file__)),
        groups=stats,
        total=totals,
        note="CPU and wall times come from process reports. Span uses seal timestamps minus reported duration and includes gaps. Peak is the largest single-process working set. Counts exclude this new manifest.",
    )


def run(args):
    base = args.root / BASE
    validate(
        not any(args.output.resolve().is_relative_to((base / f).resolve()) for f in FOLDERS),
        "store manifest separately",
    )
    rows, summary = collect(base, args.scope)
    args.output.mkdir(parents=True, exist_ok=False)
    table = args.output / "records.tsv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary["records_sha256"] = digest(table)
    (args.output / "inventory.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(summary["records_sha256"], summary["total"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--scope", choices=("window", "all"), required=True)
    run(cli.parse_args())
