"""Reproduce the two CPU spot checks using only the returned D5 pilot files."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

from . import multisoil_cache as cache
from . import multisoil_common as common
from . import multisoil_farm as farm
from . import multisoil_input as inputs
from . import multisoil_labels as labels
from .delivery_capture import verify
from .teacher50_store import sealed

TAG = "hybrid-multisoil-a7917665"
COMMIT = "a79176657e02bd76f66f3a860c6d85f99703abfd"
PIN = "5642703683308bf05d3706b4d6560acf7d7ce13a31020889eaeab1a6d72222be"
EXPECTED = {
    ("local01", 0): "96d3eb082953ff0755f0ee0d9708d46f539bb1479988c983276662166600ad51",
    ("local01", 1): "ed016e21b490bfea0d1fde5b74a7f43f2b487345509c237ea659d234aae141e3",
    ("single01", 0): "99e289a48e3d194b2de1922dd7ccac4402a1af35d50e92c430ce9ab79d6bb3de",
    ("paired01", 0): "e14cee2a316af781eb76318a0e0cf9f64dfcb6dfc11bf10e262600884f82e9eb",
    ("paired01", 1): "ae5d33e00c72ff9ae429ea35d04b7f8447d67492c41d1670531873b5d31e1f47",
}


def transfer(folder, key):
    code, seconds = (folder / (key + ".txt")).read_text().split()
    verify(code == "0" and float(seconds) > 0, "failed transfer")
    return float(seconds)


def window(folder, name):
    start, stop = (folder / (name + ".time")).read_text().splitlines()
    verify(start.startswith("begin ") and stop.startswith("end "), "timing")
    return float(stop.split()[1]) - float(start.split()[1])


def measure(folder, name, i, report):
    local = name == "local01"
    if local:
        elapsed = float((folder / f"{name}-{i}.seconds").read_text())
        total = elapsed
    else:
        log = (folder / f"{name}-{i}.log").read_text()
        verify("code=0" in log and EXPECTED[name, i] in log, "remote completion")
        elapsed = float(re.search(r"elapsed_s=(\S+)", log)[1])
        total = window(folder, name)
    calls = [a["wall_s"] for a in report["calls"] if a["kernel"] == "365"]
    verify(len(calls) == 4 and report["calls"][-1]["clock"] == 87600, "five years")
    build = sum(t[p]["wall_s"] for t in report["builds"].values() for p in ("lower", "compile"))
    return dict(
        site=report["site"],
        series=name,
        index=i,
        platform=report["platform"],
        jax=report["jax"],
        numpy=report["numpy"],
        cpu=report["cpu"][0],
        host=report["hostname"] if not local else "local",
        wall_s=elapsed,
        group_s=total,
        cpu_s=report["cpu_s"],
        worker_wall_s=report["wall_s"],
        compile_s=build,
        per_365_days_s=mean(calls),
        peak_mib=report["peak_mib"],
        pin=EXPECTED[name, i],
    )


def summarize(root):
    folder = root / common.OUT / "cluster" / TAG
    plan = farm.manifest(folder / "inputs/plan.json", PIN)
    verify(plan["commit"] == COMMIT and plan["last"] == 1965, "execution identity")
    rows = []
    for i, task in enumerate(plan["jobs"]):
        site = task["site"]
        start, _, _, pin = inputs.load(folder / "inputs" / "inputs" / site, site, 1965, digest=plan["stations"][site])
        teacher = common.station(root, site) / "labels-01"
        lab, _ = common.verified(teacher, site, "labels")
        verify(pin == lab["inputs"], "pilot weather")
        _, _, truth, _, _ = next(labels.read(teacher, lab, start["params"], through=1965))
        reference = None
        solo = None
        for name in ("local01", "single01", "paired01"):
            if (name, i) not in EXPECTED:
                continue
            path = folder / name / str(i)
            report, digest = sealed(path, EXPECTED[name, i])
            row = measure(folder, name, i, report)
            (current,) = farm.replay(plan, PIN, path, i, start)
            if name == "local01":
                reference = current
                verify(farm.compare(truth, current[1])["max_abs"] == 0, "local pilot did not replay")
            if name == "single01":
                solo = current
            for key, offset in (("labels", 1), ("end", 2), ("day1", 3)):
                result = farm.compare(reference[offset], current[offset])
                row[key + "_values"] = result["values"]
                row[key + "_above"] = result["above"]
                row[key + "_max_abs"] = result["max_abs"]
                if offset == 1:
                    failed = result["fields_above"]
                    row.update(
                        zero_mismatch=result["zero_mismatch"],
                        obs_max_abs=farm.compare({"obs": reference[1]["obs"]}, {"obs": current[1]["obs"]})["max_abs"],
                        cache_target_above=sum(v["fail"] for k, v in failed.items() if k in cache.TARGETS),
                        changed_fields=",".join(f"{k}={v['fail']}" for k, v in failed.items()),
                    )
                if name == "paired01" and i == 0:
                    verify(farm.compare(solo[offset], current[offset])["max_abs"] == 0, "repeatability")
            verify(digest == current[4], "run pin")
            rows.append(row)
        del reference, solo, truth
    headers = {
        k: transfer(folder, k) for k in ("transfer-code", "transfer-data", "download-single01", "download-paired01")
    }
    return rows, headers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows, headers = summarize(args.root)
    with args.output.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(headers))


if __name__ == "__main__":
    main()
