"""Read B11c evidence and bind an eligible joint head to its own backbone."""

import csv
from math import fsum, isfinite
from pathlib import Path

import jax
import numpy as np

from . import bridge_conductance as b
from . import bridge_conductance_eval as ev
from . import bridge_conductance_fit as fit
from . import bridge_conductance_predict as predict
from . import bridge_trace as trace
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_water import scripts

BASE = fit.BASE
PLAN = Path(__file__).with_name("BRIDGE_CONDUCTANCE_LIVE_PROTOCOL.md")
PROTOCOL = "e6ffc4f7d8c41dad0a8d859137b544e4f0ea31ed15b3ac07986f0d55e48712aa"
EVIDENCE = tuple(
    dict.fromkeys((*ev.source_files(), "bridge_soil_report", "bridge_humidity", "bridge_conductance_report"))
)
SOURCES = tuple(
    dict.fromkeys(
        (
            *EVIDENCE,
            "bridge_conductance_guard",
            "bridge_conductance_predict",
            "bridge_conductance_control_run",
            "architecture_model",
            "bridge_excess_transfer",
            "bridge_assess",
            "window_assess",
            "signed_audit",
            "weak_directions",
            "seed_assess",
            "batch_assess",
            "rooted_assess",
        )
    )
)
TARGETS = ("h", "dq")


def eligible(rows, roster):
    """Recompute the B11 primary comparison from site means, independent of the label on the gate."""
    expected = set(roster)
    verify(len(expected) == len(roster) == 58, "B11 site count")
    scores = {}
    for r in rows:
        if r["window"] != "late" or r["mode"] not in ("joint", "old"):
            continue
        s = r["site"]
        seed = int(r["seed"])
        v = r["variable"]
        key = (v, seed, r["mode"], s)
        values = tuple(float(r[k]) for k in ("level", "response"))
        verify(
            s in expected
            and seed in b.SEEDS
            and v in TARGETS
            and key not in scores
            and r["condition"] == "free"
            and all(isfinite(x) and x >= 0 for x in values),
            "invalid primary station record",
        )
        scores[key] = values
    flags = {}
    for v in TARGETS:
        passed = True
        for seed in b.SEEDS:
            common = [s for s in roster if all((v, seed, k, s) in scores for k in ("joint", "old"))]
            for i in range(2):
                x, y = ([scores[v, seed, k, s][i] for s in common] for k in ("joint", "old"))
                n = sum(a < b_ for a, b_ in zip(x, y, strict=True))
                passed &= len(common) == 58 and n >= 30 and fsum(x) < fsum(y)
        flags[v] = bool(passed)
    return [v for v in TARGETS if flags[v]]


def gate(root, ident, digest):
    physical, a, cache, c = fit.inputs(root)
    location = root / BASE / "report"
    receipt = read_json(location / "complete.json")
    r = read_json(location / "run.json", digest)
    verify(
        sha(PLAN) == PROTOCOL
        and receipt == dict(run=digest)
        and r["archive"] == a
        and r["proposal"] == c
        and r["runtime"] == ident == physical["runtime"]
        and r["source"] == scripts(EVIDENCE)
        and r["protocol"] == b.PROTOCOL
        and set(r["jobs"]) == {f"{m}/{s}" for m in b.MODES for s in b.SEEDS},
        "B11c complete evidence",
    )
    path = location / "BRIDGE_CONDUCTANCE_EVAL_SITES.tsv"
    verify(sha(path) == r["files"]["sites"]["sha"], "station table")
    with path.open(encoding="utf8", newline="") as f:
        flags = eligible(csv.DictReader(f, delimiter="\t"), physical["sites"])
    selected = r["gate"]["selected_for_carbon_feedback"]
    verify(
        flags == selected == [k for k in TARGETS if r["gate"]["processes"][k]["eligible"]],
        "B11c eligibility discrepancy",
    )
    verify(flags, "no process qualified for B11d")
    for key, job in r["jobs"].items():
        mode, s = key.split("/")
        evaluation, proof = ev.sealed(root / BASE / "eval" / key)
        verify(
            job["report"] == proof
            and not evaluation["pilot"]
            and evaluation["mode"] == mode
            and evaluation["seed"] == int(s)
            and evaluation["archive"] == a
            and evaluation["proposal"] == c
            and evaluation["sites"] == physical["sites"],
            "B11c job mismatch",
        )
    return physical, cache, dict(report=digest, selected=flags, sites=r["files"]["sites"]["sha"], archive=a, proposal=c)


def candidate(root, seed, ident, gate_sha):
    root = Path(root)
    physical, cache, chosen = gate(root, ident, gate_sha)
    selection = chosen["selected"]
    meta, digest = fit.verified(root, "joint", seed)
    evaluation, proof = ev.sealed(root / BASE / "eval/joint" / str(seed))
    stored = meta["epochs"][-1]["checkpoint"]
    verify(evaluation["checkpoint"] == dict(report=digest, **stored) and meta["runtime"] == ident, "B11 joint weights")
    params = fit.restore(root / BASE / "fit/joint" / str(seed), meta)
    data = trace.inputs(root, ident)
    p, norm, ck = trace.weights(root, ident, data, "extended", seed)
    verify(
        ck == cache["checkpoints"][str(seed)]
        and sorted(data.rows) == physical["sites"]
        and sum(x.size for x in jax.tree.leaves(p)) == 34512
        and sum(x.size for x in jax.tree.leaves(params)) == b.PARAMETERS,
        "B11 M48 and correction provenance",
    )
    head = predict.Correction(
        params, ev.day.normalization(physical), np.bool_("h" in selection), np.bool_("dq" in selection)
    )
    info = dict(
        seed=seed,
        checkpoint=ck,
        head=dict(fit=digest, evaluation=proof, weights=stored, parameters=b.PARAMETERS),
        gate=chosen,
    )
    return p, norm, head, info


def ready(root, seed, ident, gate_sha):
    p, norm, head, info = candidate(root, seed, ident, gate_sha)
    proofs = {}
    for s in b.SEEDS:
        path = Path(root) / BASE / "control" / str(s)
        seal = read_json(path / "complete.json")
        r = read_json(path / "run.json", seal["run"])
        verify(
            seal == dict(run=seal["run"], seed=s)
            and r["passed"]
            and not (path / "failure.json").exists()
            and r["runtime"] == ident
            and r["source"] == scripts(SOURCES)
            and r["protocol"] == PROTOCOL
            and r["binding"]["gate"] == info["gate"]
            and r["binding"]["seed"] == s
            and r["physics"] == trace.replay.PHYSICS
            and (s != seed or r["binding"] == info),
            "B11d input controls",
        )
        proofs[str(s)] = seal["run"]
    return p, norm, head, dict(**info, control=proofs)
