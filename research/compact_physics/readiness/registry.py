"""Frozen, training-only inventory. Never load network weights, fit arrays or test targets."""

import csv
import json
import subprocess
from pathlib import Path

from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment
from ..atlas import consumer, source

RC = "587ed91e1e3888084a01248ade731e8d891fc49c"
D9 = "6cba639ed5f575657b87b940271deca1e2ea05be"
MANIFEST = "8889deddfa87de5e1d39d07ca109f5cf48811acc072c6e1a8dab0bb2274f8287"
CONFIG = "3e3ec5c4518ebf4d470c60eda3e9bd6ddfd22e5c6dee473694f2409f17e619af"
HOME = Path("outputs/research/compact-physics/20261228-teacher-readiness")
STATIONS = "da196c1f59f5a77ce4f161716c76a09dff81d1744960d0c130074a6599236865"
EVIDENCE = "fc25ab9e86bd939c80d41ff3a28f8dd256dee35c1d175b6aec8740da9c78d615"
BASE = "research/monthly_coarse_graining"


def fixed(name):
    return subprocess.check_output(["git", "show", D9 + ":" + BASE + "/" + name], cwd=source.ROOT)


def table(raw, pin):
    verify(sha(raw) == pin, "wrong table digest")
    return list(csv.DictReader(raw.decode("utf8").splitlines(), delimiter="\t"))


def unique(rows):
    by = {r["site"]: r for r in rows}
    verify(len(rows) == len(by), "duplicate station")
    return by


def crosscheck(train, summary, details, files):
    verify(train.keys() == summary.keys() == details.keys() and len(train) == 451, "training scope")
    for s, r in summary.items():
        v = details[s]
        verify(r["soil"] == train[s]["njsc"] and all(v[k] == x for k, x in r.items()), "different ledger")
        verify(r["in_last"] == r["last_update"] == str(int(r["reason"] == "included")), "epoch or exclusion changed")
    active = {s for s, r in summary.items() if r["in_last"] == "1"}
    verify(len(active) == 363 and {r["site"] for r in files} == active, "final epoch coverage")
    for row in files:
        d = details[row["site"]]
        verify(
            row["provider"] == d["provider"]
            and row["soil"] == d["soil"]
            and row["tensor"] == d["train_batch_hash"]
            and row["index"] == d["index"],
            "different D9 input",
        )


def ledger(root):
    raw = fixed("ATLAS_MANIFEST.json")
    verify(sha(raw) == MANIFEST, "D9 release")
    m = json.loads(raw)
    train = source.roster()
    verify(
        m["physics"] == source.PHYSICS
        and m["split"] == sha(fixed("ATLAS_SPLIT.tsv")) == source.SPLIT
        and m["protocol"] == sha(fixed("ATLAS_PROTOCOL.md")) == source.PLAN
        and m["campaign"] == source.NAME,
        "D9 identity",
    )
    for key, pin in consumer.D9_CODE.items():
        verify(sha(fixed(key + ".py")) == pin, "changed D9 reader")
    train_rows = unique(table(fixed("ATLAS_TRAINING.tsv"), m["tables"]["ATLAS_TRAINING.tsv"]))

    def load(folder, name):
        d = root / source.HOME / folder
        r = store.sealed(d, m["pins"][folder])[0]
        verify(
            r["split"] == source.SPLIT and r["physics"] == source.PHYSICS and r["protocol"] == source.PLAN, "D9 receipt"
        )
        return r, table((d / name).read_bytes(), r["table"])

    final, rows = load("ledger/final", "training.tsv")
    d, files = load("dataset/epoch-007-01", "members.tsv")
    verify(
        final["supply"] == m["supply"]
        and d["epoch"] == 7
        and d["fit"] == m["epochs"][-1]["final"]
        and len(files) == d["files"] == 4435,
        "release set",
    )
    details = unique(rows)
    crosscheck(train, train_rows, details, files)
    return details


def check_source(args, record):
    verify(args.output.resolve().parent == (args.root / HOME).resolve(), "use independent campaign")
    verify(
        not record["status"]
        and record["physics"] == source.PHYSICS
        and sha((args.root / "configs/orchidee_man_250919.yaml").read_bytes()) == CONFIG,
        "candidate physics",
    )
    cp = "research/compact_physics"
    paths = ["jax_orchidee", BASE, cp]
    diff = experiment.git("diff", "--name-only", RC, "HEAD", "--", *paths)
    verify(
        all(f.startswith(cp + "/readiness/") or not f.endswith(".py") for f in diff.splitlines()),
        "candidate code changed",
    )
    record.update(
        candidate_revision=RC,
        trees={path: experiment.git("rev-parse", RC + ":" + path) for path in paths},
        final_d9=D9,
        manifest=MANIFEST,
        config=CONFIG,
        readiness_sources={p.name: sha(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("*.py"))},
        registered=False,
        training_ready=False,
        derivatives_qualified=False,
    )
    db = source.Snapshot(args.root, record)
    return db, ledger(args.root)
