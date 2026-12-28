"""Read the frozen trio and eight-site preflight. Never run a simulation or issue training credentials."""

import argparse
import json
import tarfile
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import feedback_report as held
from . import paired, panel, portable, resume, study_checks

TRIO = "9095d7ee5e2f5266c794b062b4c51a0d70015e25846aaffadb0122881591f359"
REREAD = "083bda40d4691311a84370835db5e1ee7af0a5bac56dd639244fe70484d50502"


def legacy(preflight, old):
    """Distinguish the old ten-column check from the old origin and boundary checks."""
    ref = preflight["reference"]
    pins = preflight["pins"]
    verify(
        old["site"] == preflight["site"]
        and old["njsc"] == preflight["usda"]
        and old["inputs"] == pins["input"]
        and old["native"] == pins["native"]
        and old["physical"] == pins["physical"]
        and old["through"] == 2010
        and old["full"]
        and old["daily"] == ref["legacy"]
        and len(old["annual"]) == len(ref["annual_pins"]) == 50,
        "legacy source",
    )
    issues = {}
    for y, pin in ref["annual_pins"].items():
        a = old["annual"][y]
        verify(a["pin"] == pin and (y not in ref["stocks"] or a["native"] == ref["stocks"][y]), "annual anchor")
        for part in ("january", "state"):
            if a[part]["beyond"]:
                issues[f"{y}/{part}"] = sorted(a[part]["failed"])
    verify(
        not old["passed"] or (not issues and old["daily"]["passed"] and not old["invalid_years"]), "inconsistent gate"
    )
    end = ref["stocks"]["2010"]
    return dict(
        usda=preflight["usda"],
        pins=pins,
        identity=preflight["source"],
        min_air_K=preflight["met"]["min_K"],
        full_jax=dict(
            end=end,
            net_1995_2010=[b - a for a, b in zip(ref["stocks"]["1995"], end, strict=True)],
            zero_days=ref["zero_gpp"],
            negative_days=ref["negative_gpp"],
        ),
        historical=dict(
            code=old["git"], daily=old["daily"], issues=issues, invalid_years=old["invalid_years"], strict=old["passed"]
        ),
        unified_50y="not_evaluated_by_preflight",
        training_ready=False,
    )


def reread(linux, windows):
    """Keep the different platform summations; do not use a tolerance to declare the receipts equal."""
    verify(
        linux["job"] == study_checks.JOB
        and set(linux["sites"]) == set(study_checks.REPORTS)
        and not linux["release"]
        and not linux["training_ready"]
        and not linux["integrated_steps"],
        "reader scope",
    )
    differences = {}
    for site, pin in study_checks.REPORTS.items():
        row = linux["sites"][site]
        verify(row["report"] == pin and row["bits_different"] == [0, 0] and row["values"] == 901550, "control inputs")
        for y in ("1961", "1962"):
            a = row["recomputed"][y]
            b = windows["sites"][site]["recomputed"][y]
            verify(a == row["supply"][y]["readback"], "different Linux reread")
            if a["transpot_mm"] != b["transpot_mm"]:
                differences[f"{site}/{y}"] = dict(linux=a["transpot_mm"], windows=b["transpot_mm"])

    def omit_local_sums(data):
        clone = json.loads(resume.dump(data))
        for obs in clone["sites"].values():
            for yr in ("1961", "1962"):
                obs["recomputed"][yr].pop("transpot_mm")
        return resume.dump(clone)

    verify(omit_local_sums(linux) == omit_local_sums(windows), "other cross-platform receipt differences")
    return differences


def summarize(parent):
    import hashlib

    batch = parent / "20261228-compact-panel"
    diag = batch / "diagnostics"
    root = diag / "paired-01"
    study = json.loads(portable.decode(root / "study.json", held.STUDY))
    plan = json.loads(portable.decode(batch / "deploy-03/plan.json", study["plan"]))
    home, inspection = held.product(root / "checks", held.CHECK)
    rows = json.loads((home / "inspection.json").read_bytes())
    verify(
        not inspection["integrated_steps"]
        and study["inspection"] == held.CHECK
        and set(rows) == set(plan["sites"]) == set(paired.SITES)
        and plan["protocol"] == portable.identity("paired")
        and not study["release"]
        and not study["training_ready"],
        "wrong study",
    )
    result = {}
    for s in paired.SITES:
        p = plan["sites"][s]
        verify(rows[s]["source"] == p["identity"] and rows[s]["pins"] == p["pins"], "different plan")
        old = parent.parent / "monthly_coarse_graining/joint_ac0e292d/sites" / s / "pairs-01/run.json"
        result[s] = legacy(rows[s], json.loads(portable.decode(old, p["pins"]["pairs"])))
    linux = json.loads((home / "trio.json").read_bytes())
    win = json.loads(portable.decode(diag / "trio-readback-01.json", REREAD))
    sums = reread(linux, win)
    trio = {}
    with (batch / "trio-01.tar").open("rb") as f:
        verify(hashlib.file_digest(f, "sha256").hexdigest() == TRIO, "changed archive")
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:") as tar:
            for s, pin in study_checks.REPORTS.items():
                (m,) = (
                    m for m in tar if m.name.startswith("sites/" + s + "/attempt-") and m.name.endswith("/run.json")
                )
                buf = tar.extractfile(m).read()
                verify(sha(buf) == pin, "archive report")
                r = json.loads(buf)
                item = linux["sites"][s]
                verify(
                    r["site"] == s
                    and r["job"] == study_checks.JOB
                    and not r["release"]
                    and panel.prefix_checks(r) == r["result"] == item["result"],
                    "incorrect prefix",
                )
                if s in result:
                    verify(
                        r["source"] == result[s]["identity"]
                        and all(result[s]["pins"][k] == v for k, v in r["pins"].items()),
                        "changed input",
                    )
                obs = r["runs"]["supply"]["observed"]
                trio[s] = dict(
                    receipt=item,
                    pins=r["pins"],
                    usda=r["runs"]["plain"]["njsc"],
                    air_min_K=r["met"]["min_K"],
                    params=r["params"],
                    arjv=r["arjv"],
                    side_bytes=sum(o["compressed"] for o in obs.values()),
                    phase={
                        k: sum(v["summary"][k] for v in r["runs"]["plain"]["years"].values())
                        for k in ("hydro_steps", "thermal_steps")
                    },
                )
    return dict(
        scope="17763127_and_preflight_only",
        study=held.STUDY,
        archive=TRIO,
        windows=REREAD,
        summation_differences_mm=sums,
        trio=trio,
        preflight=result,
        release=False,
        training_ready=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path, help="outputs/research/compact-physics")
    print(resume.dump(summarize(p.parse_args().parent)).decode(), end="")
