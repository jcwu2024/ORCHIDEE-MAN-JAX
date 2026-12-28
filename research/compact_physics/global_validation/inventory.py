"""Pin the paper population, immutable raw inputs and historical Compact transactions.

Read configuration only from the paper archive. The D9 split is an isolation label,
never an eligibility mask. There is no lookup of Hybrid evaluation targets.
"""

import argparse
import csv
import json
import re
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference
from jax_orchidee.driver.run_def_materialization import materialize_case_run_def_values, read_run_def_values
from research.monthly_coarse_graining import bridge_cold_native as native
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..atlas import source

RC = "587ed91e1e3888084a01248ade731e8d891fc49c"
BASE = "9c9fbbb79c11de958db6a09ec8c50b99e4684fcd"
TREE = "ccbc734ca4a3db133e661319df600a8e60f1081a"
CONFIG = "3e3ec5c4518ebf4d470c60eda3e9bd6ddfd22e5c6dee473694f2409f17e619af"
SOLAR = "c5c1782f24157149e0f2b3a9cc79ae91778e4b6a8f7b439ea689dbb89e16f5b2"
OCT = "c5840397d03e6148138a7c70e701738d8fbb14fe5ec0718c06edf7d85cec1843"
MAIN = "26356464c9515a4428577f20c5cd734d84d638d9b5afea307fecfde6fb0da56d"
PLAN = "9c68b146f25098467cf26ef66726a2aa912821688b23a645061be6605ef4b4b4"
SCREEN = "10978bbd4c9ecb8a1d8a41f664081c7bae658d60858679cea54ee68441a71224"
SITE_LIST = "d49e2c5e016e6c72fba3ec252fd4bb87b865e9bb9ee856945a28938ea54e2d9a"
PKG = Path("research/compact_physics")
MONTH = Path("research/monthly_coarse_graining")
ROOT = Path("outputs/research/compact-physics")
MAIN_REF = Path("outputs/reviews/main-physics-20261228/teacher-release-readiness")
DECK_VEG = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/data/INPUTDIR_ZZ/PFT1860_mangr_025deg.nc"


def git(*args):
    return subprocess.check_output(["git", *map(str, args)])


def pinned(p, digest):
    data = p.read_bytes()
    verify(sha(data) == digest, str(p))
    return data


def dump(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode()


def save(path, obj):
    with path.open("xb") as h:
        h.write(dump(obj))


def roster(root):
    name = Path("manifests/landpoints_669.json")
    ids = []
    for path in (name, root / name):
        b = path.read_bytes().replace(b"\r\n", b"\n")
        verify(sha(b) == SITE_LIST, "paper index")
        # Only the ID array. Do not deserialize the target-bearing section.
        col = b.split(b'"selected_landpoint_ids": [', 1)[1].split(b"]", 1)[0]
        ids.append(json.loads(b"[" + col + b"]"))
    loc = root / "reference/OUT/orc_calibrate_250919_sen/arg2_1.0"
    raw = sorted(d.name for d in loc.iterdir() if d.is_dir() and re.fullmatch(r"\d{3}\.0-\d{3}\.0", d.name))
    verify(ids[0] == ids[1] and sorted(ids[0]) == raw and len(raw) == len(set(raw)) == 669, "paper population")
    body = git("show", source.D9 + ":" + str(MONTH.as_posix()) + "/ATLAS_SPLIT.tsv")
    verify(sha(body) == source.SPLIT, "split")
    tags = {
        r["site"]: {k: r[k] for k in ("site", "longitude", "latitude", "role", "njsc")}
        for r in csv.DictReader(body.decode().splitlines(), delimiter="\t")
    }
    verify(
        sorted(tags) == raw and Counter(v["role"] for v in tags.values()) == dict(train=451, dev=68, test=150),
        "unchanged split",
    )
    return {
        s: dict(
            site=s, longitude=int(v["longitude"]), latitude=int(v["latitude"]), isolation=v["role"], njsc=int(v["njsc"])
        )
        for s, v in sorted(tags.items())
    }


def proof(root, site):
    ref = resolve_paper_landpoint_reference(root, site)
    verify(
        ref.layout == "raw_server_copy"
        and ref.output_dir.resolve().is_relative_to(
            (root / "reference/OUT/orc_calibrate_250919_sen/arg2_1.0" / site).resolve()
        ),
        "raw site",
    )
    v = materialize_case_run_def_values(
        base_used_run_def=ref.used_run_def, case_run_def=ref.run_def, base_is_fortran_used_truth=True
    )
    original = read_run_def_values(ref.run_def)
    verify(
        all(v[k] == "NONE" for k in native.NATIVE) and float(v["TIME_SKIP"]) == 0 and v["IMPOSE_VEG"] == "y",
        "cold deck",
    )
    keys = [k + "__00014" for k in native.NAMES]
    x = [float(v[k]) for k in keys]
    verify(all(abs(a - float(original[k])) <= 1e-13 for a, k in zip(x, keys, strict=True)), "original parameter arm")

    def render():
        return "".join(f"{k} = {v[k]}\n" for k in sorted(v)).encode()

    local = sha(render())
    v["VEGETATION_FILE"] = DECK_VEG
    deck = render()
    paper = dict(
        site=site,
        year=1961,
        original=ref.run_def.relative_to(root).as_posix(),
        used=ref.used_run_def.relative_to(root).as_posix(),
        original_sha=sha(ref.run_def.read_bytes()),
        used_sha=sha(ref.used_run_def.read_bytes()),
        parameter_readback=x[:4],
        arjv=x[4],
        config=CONFIG,
        local=local,
        deck=sha(deck),
        compared_keys=len(v),
        restart={k: v[k] for k in native.NATIVE},
    )
    return paper, deck


def checked(folder, digest):
    verify(
        json.loads((folder / "complete.json").read_bytes()) == {"report": digest}
        and not (folder / "failure.json").exists(),
        "unsealed",
    )
    return json.loads(pinned(folder / "run.json", digest))


def historical(root):
    def rows(name):
        return list(
            csv.DictReader(
                git("show", BASE + ":" + PKG.as_posix() + "/" + name + ".tsv").decode().splitlines(), delimiter="\t"
            )
        )

    exp = root / ROOT
    prior = {r["site"]: r for r in rows("READINESS_SITES") if r["compact"] in ("paired", "pair_failed")}
    pins = {r["run"]: r["sha256"] for name in ("ATLAS_RUNS", "READINESS_RUNS") for r in rows(name)}
    old = {}
    for s, decision in prior.items():
        pilot = s in ("283.0-089.0", "287.0-087.0")
        name = ("pilot-" if pilot else "station-") + s + "-01"
        folder = exp / ("20261228-teacher-readiness" if pilot else "20261227-atlas-recovery") / name
        r = checked(folder, pins[name])
        p = checked(folder / "physical", r["physical"][1])
        pair = checked(folder / "pair", r["pair"][1])
        verify(
            r["site"] == s == p["site"] == pair["site"]
            and pair["full"]
            and pair["trace_and_regression"]
            and len(pair["annual"]) == 50
            and len(pair["phase_states"]) == 101
            and pair["daily"]["days"] == 18250
            and r["passed"] == (decision["compact"] == "paired")
            and p["arm"] == "base"
            and p["physics"] == source.PHYSICS
            and (p["first_clock"], p["last_clock"]) == (1, 876000)
            and p["control"]["bits_different"] == 0
            and p["control"]["values"] == 3275529,
            "prior pair",
        )
        for k in ("phase_scan.py", "phase_long.py", "transition.py", "domain.py"):
            verify(p["sources"][k] == sha((PKG / k).read_bytes()), "changed kernel " + k)
        for mode, row in p["runs"].items():
            verify(
                len(row["years"]) == 50
                and row["audit"]["last_clock"] == 876000
                and len(row["files"]) == (103 if mode == "plain" else 113),
                "missing mode",
            )
            for key in ("daily", "step1", "day1", "1995", "1996", "2010"):
                pinned(folder / "physical" / mode / (key + ".npz"), row["files"][key])
        old[s] = dict(
            campaign="readiness",
            host="Windows",
            pin=pins[name],
            reference=r["reference"],
            path=folder.relative_to(root).as_posix(),
            passed=r["passed"],
            input=r["inputs"],
            commit=r["commit"],
            pair=r["pair"][1],
        )
    folder = exp / "20261228-compact-eight"
    newest = json.loads(pinned(folder / "review/annual-01.json", OCT))
    verify(
        newest["candidate"] == RC
        and len(prior) == 13
        and len(newest["sites"]) == 8
        and not (old.keys() & newest["sites"].keys()),
        "reuse counts",
    )
    for s, r in newest["sites"].items():
        verify(
            not any(r["control"]["changed"])
            and r["control"]["toggles"][0] == 3275529
            and len(r["new"]["annual"]) == 50,
            "old switches",
        )
        old[s] = dict(
            campaign="eight",
            host="Linux",
            pin=r["pin"],
            reference=r["inputs"]["native"],
            path=folder.relative_to(root).as_posix(),
            passed=r["outcome"] == "research_pair_passed",
            input=r["inputs"]["input"],
            commit=newest["code"],
            job=r["job"],
        )
    return old


def inputs_from_log(root, log):
    report = json.loads(
        pinned(root / "outputs/research/monthly_coarse_graining/teacher_bulk_f660541f/files-01/run.json", inputs.FILES)
    )
    files = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.startswith("INPUT "):
            _, key, digest, size, mt, ct, ino = line.split()
            verify(key.startswith("data/") and ".." not in key and key not in files, "unique raw input")
            files[key] = dict(sha256=digest, size=int(size), mtime_ns=int(mt), ctime_ns=int(ct), inode=int(ino))
    for y, m in report["years"].items():
        entry = files[f"data/forcing/cruncep_twodeg_{y}.nc"]
        verify(
            tuple(entry[k] for k in ("sha256", "size")) == tuple(m[k] for k in ("sha256", "size")), "changed CRUNCEP"
        )
    verify(len(files) == 66 and len(report["years"]) == 50, "asset receipt")
    return files


def package(root, output, asset_log):
    verify(
        sha((root / "configs/orchidee_man_250919.yaml").read_bytes())
        == sha(Path("configs/orchidee_man_250919.yaml").read_bytes())
        == CONFIG,
        "paper yaml",
    )
    verify(
        not git(
            "diff",
            "--name-only",
            RC,
            "--",
            "jax_orchidee",
            MONTH,
            *(PKG / k for k in ("phase_long.py", "phase_scan.py", "domain.py", "transition.py")),
        ),
        "candidate change",
    )
    sites = roster(root)
    existing = historical(root)
    entries = inputs_from_log(root, asset_log)
    meta = {
        r["site"]: r
        for r in csv.DictReader(pinned(root / MAIN_REF / "decision-matrix.csv", MAIN).decode().splitlines())
        if r["full_pin"]
    }
    verify(
        len(meta) == 65 and set(existing) <= set(meta) and all(sites[s]["isolation"] != "test" for s in meta),
        "reference scope",
    )
    w = git("show", source.D9 + ":" + MONTH.as_posix() + "/atlas_weather.py")
    verify(sha(w) == SOLAR, "frozen DIM2")
    output.mkdir(exist_ok=False)
    with zipfile.ZipFile(output / "decks.zip", "x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("weather.src", w)
        for s, row in sites.items():
            row["reference"] = (
                None
                if s not in meta
                else {k: meta[s][k] for k in ("full_pin", "full_source", "platform", "full_scientific_check")}
            )
            row["reuse"] = existing.get(s)
            if s in existing:
                verify(
                    sites[s]["isolation"] == "train" and meta[s]["full_pin"] == existing[s]["reference"],
                    "reference mismatch " + s,
                )
            try:
                p, data = proof(root, s)
            except (OSError, ValueError, KeyError, AssertionError) as exc:
                row["input_issue"] = str(exc)
                continue
            row["paper"] = p
            z.writestr(s + ".def", data)
    plan = dict(
        version=1,
        base=BASE,
        physics=source.PHYSICS,
        monthly=TREE,
        candidate=RC,
        split=source.SPLIT,
        roster=SITE_LIST,
        config=CONFIG,
        weather=SOLAR,
        years=[1961, 2010],
        step=1800,
        calendar="noleap",
        asset_log=sha(asset_log.read_bytes()),
        files=entries,
        decks=sha((output / "decks.zip").read_bytes()),
        sites=sites,
        release=False,
        training=False,
        assimilation=False,
    )
    save(output / "population.json", plan)
    print(
        "roster",
        len(sites),
        "reused",
        len(existing),
        "references",
        len(meta),
        "inputs",
        sum("paper" in r for r in sites.values()),
        "pin",
        sha(dump(plan)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("root", "output", "asset-log"):
        p.add_argument("--" + a, type=Path, required=True)
    a = p.parse_args()
    package(a.root, a.output, a.asset_log)
