import numpy as np
import pytest

from research.monthly_coarse_graining import forward_deployment as fd


def fake_case(base_ok=True, orig_ok=True, decision=True):
    choose = fd.transfer_check.decide(
        np.full(78, 2.0 if decision else 0.0), np.full(78, 1.0), np.zeros(78), np.ones(78)
    )
    entry = dict(
        status="ok",
        decision=choose,
        site="x",
        tag="mix1-noise1",
        arm="mix1",
        noise=1,
        parameters_original=[4.0, 1.0, 1.0, 1.0],
        parameters_selected=[4.0 if decision else 3.0, 1.0, 1.0, 1.0],
        parameters_base=[3.0, 1.0, 1.0, 1.0],
        original_multipliers=[1.1] * 4,
        archive="proof",
    )
    base = dict(status="ok", physical={"status": "ok"}, parameters=entry["parameters_base"])
    proposal = dict(
        status="ok",
        physical={"status": "ok"},
        parameters=entry["parameters_original"],
        short_sha="proof",
        q=entry["original_multipliers"],
    )
    arms = {"base": base, "truth": base, "main": proposal}
    record = dict(site="x", tag="mix1-noise1", arms=arms)
    s = {"base": {"rms_in_sigma": 3.0} if base_ok else None, "main": {"rms_in_sigma": 5.0} if orig_ok else None}
    scores = dict(windows={fd.WINDOW: dict(physical=s)})
    return record, entry, scores


def test_decisions_are_not_optimized_on_later_truth():
    r, e, s = fake_case()
    a = fd.one("main", r, e, s)
    assert a["delivered"] == 5.0 and a["delivered_vs_base"] == "degraded"
    r, e, s = fake_case(decision=False)
    b = fd.one("main", r, e, s)
    assert b["delivered"] == 3.0 and b["delivered_vs_proposal"] == "improved"
    assert fd.summarize([b])["blocked_future_loss"] == ["x"]
    s["windows"][fd.WINDOW]["physical"]["main"]["rms_in_sigma"] = 0.0
    c = fd.one("main", r, e, s)
    assert c["delivered"] == 3.0 and fd.summarize([c])["foregone_future_gain"] == ["x"]


def test_missing_proposal_is_not_replaced_and_unpaired_selection_is_separate():
    a = fd.one("main", *fake_case(orig_ok=False))
    assert a["delivered"] is None and not a["common"]
    b = fd.one("main", *fake_case(orig_ok=False, decision=False))
    assert b["delivered"] == 3.0 and not b["common"]
    assert fd.summarize([a, b])["delivered_scores"] == 1
    assert fd.summarize([a, b])["scores"]["baseline"]["n"] == 0
    assert fd.select("metric", None) is None


def test_changed_decision_parameters_or_target_are_rejected():
    r, e, s = fake_case()
    e["decision"]["accepted"] = False
    with pytest.raises(ValueError, match="acceptance"):
        fd.one("main", r, e, s)
    r, e, s = fake_case()
    e["parameters_selected"] = [1] * 4
    with pytest.raises(ValueError, match="returned parameters"):
        fd.one("main", r, e, s)
    e["noise"] = 0
    with pytest.raises(ValueError, match="target"):
        fd.one("main", r, e, s)


def test_unavailable_physics_keeps_original_slot_and_grid():
    fd.check_file(fd.PLAN, fd.PLAN_SHA)
    r, e, s = fake_case(base_ok=False, orig_ok=False)
    e.update(status="physical_unavailable", decision=None)
    for key in r["arms"]:
        r["arms"][key] = dict(status="unavailable")
    row = fd.one("main", r, e, s)
    assert row["selected"] is row["delivered"] is None
    result = fd.summarize([row])
    assert result["planned"] == 1 and result["decided"] == result["common"] == 0
    grid = fd.targets(["x", "y"])
    assert len(grid) == 20 and ("x", "mix4-noise0") in grid and ("y", "base-noise1") in grid
