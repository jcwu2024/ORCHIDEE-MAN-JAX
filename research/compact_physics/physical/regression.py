"""Compare existing physical signatures, without loading any past state into a run.

The older 95-site and nine-site studies answer separate questions. A
successful comparison cannot supply a missing station in the new campaign.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..renewal import records
from . import verification
from .route_audit import write_table
from .window_review import source

PANEL = "cb976621f82512a4733582d72a3139d15d744e3b9bcb1dd1a0e1022b85589d3c"
FORMER = "d56b3695e588e4f37d7ff1bf4ce1fd8f4bfab0c6"
NINE = "105ccda6e35f15e86e21cd847bfebe33b337b89b8ccce1088128374012479ffa"
SOURCE = "21f8b010c6aaecdc2f91222a789e3af35c25bf24"
CONTROL = {
    "141.0-075.0": "44387ac577656c1e19956948cbfd58795eb722a8f3487f62b71e31e738ee5dba",
    "249.0-113.0": "5fd8a99a3cf6d478cb1de4908438f5f9bb2bbd916017f9a4f7163211a1765ad6",
}
SIZES = dict(first=104, jan=70, dec=70, history=32)


def signatures(directory):
    p = directory / "20261229-candidate-95"
    old = p / "decision-01"
    report = records.data(old / "report.json", PANEL)
    cases = source(old / "sites.tsv", report["files"]["sites.tsv"])
    runs = {}
    stopped = {}
    for r in cases:
        k = r["site"]
        batch = {"17784817": "probes-01", "17784927": "panel-01"}[r["job"]]
        if r["status"] == "physical_exit":
            stopped[k] = r
            continue
        verify(r["status"] == "complete", "unverified status")
        runs[k] = (p / "results" / batch, r["role"], r["receipt"], "boundary", FORMER, r["job"])
    verify(len(cases) == 95 and len(stopped) == 9 and len(runs) == 86 and not runs.keys() & stopped.keys(), "95 design")
    a = directory / "20261230-source-water"
    path = a / "assessment-01"
    report = records.data(path / "report.json", NINE)
    verify(report["source"] == SOURCE and not report["release"], "water authority")
    for role in ("train", "test"):
        name = role + "/controls.tsv"
        for r in source(path / name, report["files"][name]):
            k = r["site"]
            verify(
                r["old_pin"] == stopped[k]["receipt"]
                and role == r["role"] == stopped[k]["role"]
                and r["first_k"] == stopped[k]["exit_k"]
                and k not in runs,
                "wrong predecessor",
            )
            runs[k] = (a / "results/nine-01", role, r["pin"], "water", SOURCE, report["job"])
    verify(len(runs) == 95 and not runs.keys() & CONTROL.keys(), "prior scope")
    for k, pin in CONTROL.items():
        runs[k] = (p / "results/probes-01", "train", pin, "control", FORMER, "17784817")
    for k, (folder, role, pin, arm, code, job) in runs.items():
        path = folder / role / k
        prior = records.data(path / "run.json", pin)
        verify(
            (path / "receipt").read_text().strip() == pin
            and prior["key"] == k
            and prior["input"]["role"] == role
            and prior["code"] == code
            and prior["job"] == job
            and not prior["release"]
            and prior["status"] == "complete"
            and prior["validated_days"] == 18250
            and prior["through"] == 2010,
            "wrong prior signature",
        )
        yield k, role, arm, pin, prior


def compare(now, prior):
    a, b = now["input"], prior["input"]
    # Drop only legacy strata, failure time and the newly added derived days hash.
    verify(
        set(b) - set(a) == {"old_k", "previous", "group"}
        and set(a) - set(b) == {"days_digest"}
        and len(a["weather"]) == len(b["weather"]) == 50,
        "unexpected input schema",
    )
    changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
    outcome = dict(inputs=not changed, changed_inputs=",".join(changed))
    for name, size in SIZES.items():
        first, last = (r["files"][name] for r in (prior, now))
        verify(first["fields"] == last["fields"] == size, "incompatible arrays")
        outcome[name] = first["arrays"] == last["arrays"]
    outcome["equal"] = outcome["inputs"] and all(outcome[k] for k in SIZES)
    return outcome


def run(folder, pin, out):
    run = verification.checked(folder, pin)
    verify(not run["pilot"], "no pilot")
    old = {key: (role, arm, digest, m) for key, role, arm, digest, m in signatures(folder.parent.parent)}
    found = set()
    files = {}
    totals = Counter()
    for role in verification.harvest.GROUPS:
        rows = []
        with ZipFile(folder / (role + ".zip")) as f:
            index = json.loads(f.read("index.json"))
            for k in sorted(index.keys() & old.keys()):
                group, arm, digest, earlier = old[k]
                v = index[k]
                verify(group == role and k not in found, "wrong physical group")
                found.add(k)
                row = dict(site=k, role=role, arm=arm, prior=earlier["code"], pin=digest, status=v["status"])
                if v["status"] == "complete":
                    entry = f.read(k + ".json")
                    m = json.loads(entry)
                    verify(
                        sha(entry) == v["seal"]["receipt"]
                        and m["code"] == verification.PRODUCER
                        and m["role"] == role
                        and m["key"] == k
                        and m["validated_days"] == 18250
                        and not m["release"],
                        "current archive",
                    )
                    row.update(current=v["seal"]["receipt"], **compare(m, earlier))
                rows.append(row)
                totals[arm] += 1
                if row.get("equal"):
                    totals[arm + "_equal"] += 1
        if not files:
            out.mkdir()
        files[role] = write_table(out / (role + ".tsv"), rows)
    verify(found == old.keys(), "missing comparison")
    return records.write(
        out / "index.json",
        records.encode(
            dict(
                files=files,
                producer=verification.PRODUCER,
                archive=pin,
                earlier=[PANEL, NINE],
                counts=dict(totals),
                release=False,
            )
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("pin")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(run(args.folder.resolve(), args.pin, args.output.resolve()))
