"""Recheck sealed forecast files and account for training interrupted across processes."""

import json
from math import fsum
from pathlib import Path

from . import window_assess
from .compact_audit import sha
from .delivery_capture import verify


def archive_checks(paths, records, successful):
    """Run after daily trajectory review. Include partial development and failed long attempts."""
    checked = {}
    counts = dict(validation=0, long=0)

    def check(path, expected):
        verify(path not in checked and sha(path) == expected, f"changed or duplicate forecast file {path}")
        checked[path] = path.stat().st_size

    def result(kind, folder, name, row):
        if row["status"] == "ok":
            check(folder / f"{name}.npz", row["daily"])
            check(folder / f"{name}-end.npz", row["final"])
            counts[kind] += 1
        else:
            verify(row["status"] == "failed" and "daily" not in row and "final" not in row, "unmarked failure")

    for site, entry in records["validation"]["sites"].items():
        for backend in window_assess.BACKENDS:
            item = entry[backend]
            if "arms" not in item:
                verify(item["status"].startswith("physical_"), "missing validation arms")
                continue
            for arm in window_assess.ARMS:
                result("validation", paths["validation"] / site / backend, arm, item["arms"][arm])

    for site, entry in records["long"]["sites"].items():
        if "backends" not in entry:
            verify(entry["status"] == "physical_failed", "missing long forecast")
            continue
        directory = paths["long"] / site
        check(directory / "reference.npz", entry["reference"])
        for backend in window_assess.BACKENDS:
            item = entry["backends"][backend]
            check(directory / backend / "attempt.json", item["attempt_receipt"])
            result("long", directory / backend, "base", item)
    verify(counts == successful, "number of reviewed predictions changed")
    return dict(forecast_files=len(checked), forecast_bytes=sum(checked.values()))


def process_costs(meta, proof):
    """Only add the costs missing from the last process. Its step history already includes prefixes."""
    runs = [meta]
    while "resume" in runs[-1]:
        current = runs[-1]
        link = current["resume"]
        folder = Path(link["folder"])
        path = folder / "run.json"
        expected = link.get("report", link.get("run"))
        verify(
            str(folder) not in proof
            and sha(path) == expected
            and not (folder / "complete.json").exists()
            and not (folder / "failure.json").exists(),
            "changed or duplicate interrupted training",
        )
        previous = json.loads(path.read_bytes())
        n = link["step"] - current.get("offset", 0)
        verify(
            link["step"] == previous["completed"] < current["completed"]
            and 0 < n == len(previous["history"])
            and previous["history"] == current["history"][:n]
            and all(previous[k] == current[k] for k in ("mode", "contract", "starting")),
            "different training prefix",
        )
        proof[str(folder)] = expected
        runs.append(previous)

    def seconds(field):
        return fsum(run[field] for run in runs[1:])

    def compilation(field):
        return fsum(
            build["build"][stage][field]
            for run in runs
            for build in run["builds"].values()
            for stage in ("lower", "compile")
        )

    return dict(
        prefix_processes=len(runs) - 1,
        prefix_cpu_s=seconds("cpu_s"),
        prefix_wall_s=seconds("wall_s"),
        training_cpu_s=meta["cpu_s"] + seconds("cpu_s"),
        training_wall_s=meta["wall_s"] + seconds("wall_s"),
        training_peak_mib=max(run["peak_mib"] for run in runs),
        build_cpu_s=compilation("cpu_s"),
        build_wall_s=compilation("wall_s"),
    )
