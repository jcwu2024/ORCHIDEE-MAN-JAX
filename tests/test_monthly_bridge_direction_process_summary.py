from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_direction_process_summary as r


def example_scores():
    sites = ["a", "b"]
    scores = {
        (m, seed, site): dict(h_mae=value, response_supply_error_abs=value, A=value, B=value, D=value)
        for m, value in (("joint", 2.0), ("rotate", 1.0))
        for seed in r.proc.SEEDS
        for site in sites
        if (m, seed, site) != ("rotate", 71, "b")
    }
    return sites, scores


def test_pairs_use_seed_specific_and_both_seed_complete_intersections():
    sites, scores = example_scores()
    means, pairs = r.comparisons(scores, sites, r.PRIMARY)

    def pick(rows, **fields):
        return next(
            x
            for x in rows
            if x["cohort"] == "all58" and x["metric"] == "h_mae" and all(x[k] == v for k, v in fields.items())
        )

    assert pick(pairs, seed=43)["n"] == 2 and pick(pairs, seed=43)["lower"] == 2
    assert pick(pairs, seed=71)["n"] == 1 and pick(pairs, seed=71)["missing"] == "b"
    assert pick(pairs, seed="both")["n"] == 1 and pick(pairs, seed="both")["delta"] == -1
    assert pick(means, seed=71, mode="joint")["n"] == 2


def test_raw_arm_rows_preserve_incomplete_sites_and_mark_complete_intersection(monkeypatch):
    sites, scores = example_scores()
    failed = ("rotate", 71, "b", "slow_plus")
    levels = {
        (*k, a): dict(h_mae=1.0)
        for k in product(r.MODES, r.proc.SEEDS, sites)
        for a in r.audit.ARMS
        if (*k, a) != failed
    }
    changes = {
        (*k, a): {
            f"{v}_{s}": 1.0
            for v in r.audit.RESPONSE_VARS
            for s in ("physical", "predicted", "error", "physical_abs", "predicted_abs", "error_abs")
        }
        for k in product(r.MODES, r.proc.SEEDS, sites)
        for a in r.audit.ARMS[1:]
        if (*k, a) != failed
    }
    seen = {
        (m, seed): {
            (site, a): "failed" if (m, seed, site, a) == failed else "ok" for site in sites for a in r.audit.ARMS
        }
        for m, seed in product(r.MODES, r.proc.SEEDS)
    }
    tables = dict(failures={failed: dict(reason="scientific failure")})
    monkeypatch.setattr(r.b10, "process_fields", lambda _: (levels, changes, scores))
    outcome, common, pooled = r.summarize(tables, sites, seen, ["b"])
    assert common == {"43": ["a", "b"], "71": ["a"]} and pooled == ["a"]
    pooled_rows = [x for x in outcome["SITE_PAIRS"] if x["seed"] == "both"]
    assert {x["site"] for x in pooled_rows} == {"a"} and all(x["delta"] == -1 for x in pooled_rows)
    entries = [x for x in outcome["ARM_LEVELS"] if x["mode"] == "rotate" and x["seed"] == 71 and x["site"] == "b"]
    assert len(entries) == 4 and all(not x["complete"] and x["rotated"] for x in entries)
    assert len(outcome["ATTEMPTS"]) == 2 * 2 * 2 * 5
    assert next(x for x in outcome["ATTEMPTS"] if x["status"] == "failed")["reason"] == "scientific failure"


def test_pairing_rejects_a_different_joint_checkpoint_or_source():
    ck, ref, proof = {"report": "rotate"}, {"report": "joint"}, {"joint": "joint"}
    data = SimpleNamespace(evidence={"source": "selection"})
    sites, control, ident = ["a"], "control", {}
    joint = dict(checkpoint=ref, control=control, selection=data.evidence, runtime=ident, sites=sites)
    rotate = dict(
        checkpoint=ck,
        joint_checkpoint=ref,
        rotation=proof,
        control=control,
        selection=data.evidence,
        runtime=ident,
        sites=sites,
    )
    r.check_pairing(rotate, joint, ck, ref, proof, ident, data, sites, control)
    with pytest.raises(ValueError, match="same-seed"):
        r.check_pairing(
            rotate, dict(joint, checkpoint={"report": "other"}), ck, ref, proof, ident, data, sites, control
        )


def test_ordinary_m48_memory_shape_is_independently_checked(tmp_path):
    path = tmp_path / "arm.npz"
    np.savez(path, **{"column.memory": np.zeros(48)})
    r.check_m48_memory(path)
    np.savez(path, **{"column.memory": np.zeros(96)})
    with pytest.raises(ValueError, match="ordinary M48"):
        r.check_m48_memory(path)
