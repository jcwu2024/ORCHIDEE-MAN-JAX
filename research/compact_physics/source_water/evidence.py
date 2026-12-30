"""Bind 9 old stops and an unaffected control without consulting learned targets."""

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import inventory
from ..renewal import cohort, judge, records
from . import contract

BASE = "d56b3695e588e4f37d7ff1bf4ce1fd8f4bfab0c6"
EXITS = "b647bf1a0979e8a0473f501627697c43b5320dd472f5c3359cb04e230d48d55d"
SITES = "80baf38dee9b4a36cc97157a69a85f6ed23148e3174842d01d057645703e3cf6"
CONTROL = "44387ac577656c1e19956948cbfd58795eb722a8f3487f62b71e31e738ee5dba"
OLD = "20261229-candidate-95"
NEW = "20261230-source-water"
KIT = "20261228-compact-669/deploy/kit-01"
GROUPS = (
    ("073.0-115.0", "081.0-113.0"),
    ("181.0-097.0", "183.0-097.0", "185.0-097.0"),
    ("299.0-115.0", "301.0-117.0", "301.0-119.0", "311.0-121.0"),
)
WATER = sum(GROUPS, ())
PILOT = (cohort.WARM, GROUPS[0][1], GROUPS[1][0], GROUPS[2][-1])


def read_sites(folder, name, pin):
    raw = inventory.pinned(folder / "decision-01" / name, pin)
    return list(csv.DictReader(raw.decode().splitlines(), delimiter="\t"))


def bindings(root):
    output = root / inventory.ROOT
    previous, kit = output / OLD, output / KIT
    exits = {x["key"]: x for x in read_sites(previous, "exits.tsv", EXITS)}
    sites = {x["site"]: x for x in read_sites(previous, "sites.tsv", SITES)}
    verify(tuple(exits) == WATER and len(sites) == 95, "old scope")
    plan = json.loads(inventory.pinned(kit / "population.json", inventory.PLAN))
    inventory.pinned(kit / "decks.zip", plan["decks"])
    cases = {}
    for key in (*WATER, cohort.WARM):
        original = exits.get(key)
        role = cohort.roster()[key]["role"]
        pin = CONTROL if original is None else sites[key]["receipt"]
        label = "probes" if key in cohort.order("probes") else "panel"
        directory = previous / "results" / (label + "-01") / role / key
        log = records.data(directory / "run.json", pin)
        verify(log["code"] == BASE and log["scope"] == label and log["key"] == key, "old execution")
        judge.bindings(key, log, plan)
        k = None
        if original is not None:
            k = int(original["k"])
            verify(
                log["status"] == "physical_exit"
                and log["exit"]["k"] == k
                and log["exit"]["reason"] == original["reason"]
                and original["role"] == role
                and log["through"] == 1960 + (k - 1) // 17520,
                "strict failure",
            )
            records.load(directory, log, "last-safe")
        else:
            verify(log["status"] == "complete" and log["through"] == 2010, "warm control")
        raw = plan["sites"][key]["paper"]
        used = inventory.pinned(root / raw["used"], raw["used_sha"])
        base = inventory.pinned(root / raw["original"], raw["original_sha"])
        # z1 is the final used configuration, not 50 independent used_run.defs.
        script_root = root / "reference/script/orc_cali_250919/sen/arg2_1.0/Job"
        relative = Path(raw["original"]).parent
        path = script_root.joinpath(*relative.parts[-3:])
        job = (path / f"Job_{key}.sh").read_bytes()
        (template,) = path.glob("run.def_*")
        text = template.read_bytes()
        loop = job.decode("latin-1")
        verify(all(v in loop for v in ("YEAR0=1961", "IITER=50", "mv out2010 z1")), "paper loop")
        for data in (job, text, base):
            verify(not re.search(rb"(?i)CHECK_(?:CWRR2?|WATERBAL|RIVERBAL)\b", data), "runtime check override")
        with zipfile.ZipFile(kit / "decks.zip") as files:
            deck = files.read(key + ".def")
        policy = contract.PaperWater(deck, source=True)
        verify(policy.deck == raw["deck"] == log["input"]["deck"], "cold input")
        verify(contract.switches(used) == contract.switches(deck), "source switches")
        verify(re.search(rb"PEAT_HYDRO\s*=\s*TRUE", used) and re.search(rb"PREF_SOIL_VEG__00014\s*=\s*4", used), "tile")
        cases[key] = dict(
            role=role,
            prior=label,
            receipt=pin,
            job=log["job"],
            k=k,
            through=log["through"],
            inputs=sha(records.encode(log["input"])),
            deck=policy.deck,
            used=raw["used_sha"],
            original=raw["original_sha"],
            template=sha(text),
            shell=sha(job),
            script=path.relative_to(root).as_posix(),
            actual=raw["used"],
            njsc=log["input"]["njsc"],
        )
    return dict(
        old=BASE,
        plan=inventory.PLAN,
        exits=EXITS,
        strict_sites=SITES,
        switches=contract.SWITCHES,
        cases=cases,
        teacher=False,
        gradient=False,
        sealed_targets=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    doc = bindings(args.root)
    path = args.root / inventory.ROOT / NEW / "deploy/cases.json"
    if args.write:
        records.write(path, records.encode(doc))
    verify(records.data(path, sha(records.encode(doc))) == doc, "wrong plan")
    print(sha(records.encode(doc)), doc["switches"])
    for name, row in doc["cases"].items():
        print(name, row["role"], row["njsc"], row["k"], row["through"], row["receipt"])
