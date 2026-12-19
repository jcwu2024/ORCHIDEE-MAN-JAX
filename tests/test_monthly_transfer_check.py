import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import daily_inverse as inverse
from research.monthly_coarse_graining import shared_transfer as transfer
from research.monthly_coarse_graining import transfer_check as check
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.daily_labels import ARMS
from research.monthly_coarse_graining.fit_horizon import write


def scaled(s):
    return np.full(check.SIZE, np.sqrt(s / check.SIZE))


def test_rule_nominal_sum_and_frozen_threshold():
    from scipy.stats import chi2

    assert check.THRESHOLD == pytest.approx(chi2.ppf(0.95, 78), abs=1e-13)
    observed = np.full(78, 0.3)
    sigma = np.linspace(0.1, 5, 78)
    base = observed + scaled(123) * sigma
    proposal = observed - scaled(100) * sigma
    d = check.decide(base, proposal, observed, sigma)
    assert d["accepted"] is True
    assert d["S_base"] == pytest.approx(123)
    assert d["S_candidate"] == pytest.approx(100)
    assert d["reason"] == "accepted"
    # A candidate only has to reduce the standardized sum, even if it exceeds the threshold.
    assert d["S_candidate"] > d["threshold"]
    json.dumps(d, allow_nan=False)


def test_rule_threshold_and_lower_equivalence():
    zero = np.zeros(78)
    ones = np.ones(78)
    t = check.THRESHOLD
    for s in (0, t, t + 5e-9):
        d = check.decide(scaled(s), zero, zero, ones)
        assert d["accepted"] is False
        assert d["reason"] == "base_within_threshold"
    assert check.decide(scaled(t + 5e-8), zero, zero, ones)["accepted"] is True
    for s in (150 - 1e-9, 150, 151):
        d = check.decide(scaled(150), scaled(s), zero, ones)
        assert d["accepted"] is False
        assert d["reason"] == "candidate_not_lower"
    assert check.decide(scaled(150), scaled(150 - 1e-7), zero, ones)["accepted"] is True


def test_invalid_decision_operands():
    x = np.ones(78)
    for bad in (np.ones(77), np.ones((78, 1)), np.full(78, np.nan), np.full(78, np.inf), np.ones(78, dtype=complex)):
        with pytest.raises(ValueError):
            check.decide(bad, x, x, x)
    for bad in (np.zeros(78), -x):
        with pytest.raises(ValueError, match="positive"):
            check.decide(x, x, x, bad)
    with pytest.raises((FloatingPointError, ValueError)):
        check.decide(x * 1e300, x, x, x)


def synthetic(tmp_path, round_name, *, base_factor=1.4, control=False, noise=0):
    site = "synthetic"
    arm = "mixed_lo" if round_name == "first" else "base" if control else "mix2"
    expected = (
        np.array(ARMS[arm]) if round_name == "first" else np.ones(4) if control else np.array([0.9, 1.1, 0.95, 1.05])
    )
    q = np.array([0.97, 1.01, 1.02, 1.03])
    seed = 19
    actual_seed = seed + inverse.HOLDOUTS.index(arm) if round_name == "first" else seed
    tag = f"{arm}-noise{noise}"
    truth = np.tile(np.arange(1.0, 7.0), (len(check.CLOCK), 1))
    base = truth.copy() if control else truth * base_factor
    candidate = truth * 1.1 if control else truth.copy()
    params = np.array([60.0, 0.01, 0.4, 20.0])
    arrays = {"base": base, arm: truth}
    plan = {"trials": {site: {"multipliers": {arm: expected.tolist()}, "seeds": {arm: actual_seed}}}}
    origin = dict(case="case", initial="initial", weather="weather")
    row = dict(site=site, status="admitted", case="case", arms={"base": "base_hash", arm: "truth_hash"})
    row["report" if round_name == "first" else "run"] = "label_hash"
    reference = check.proof(row, arm, params, expected, round_name)
    base_reference = check.proof(row, "base", params, np.ones(4), round_name)
    clean = transfer.project(truth[: check.CAL])
    sigma = inverse.normalize(clean)
    observed = clean + np.random.default_rng(actual_seed).normal(size=clean.shape) * sigma * noise
    folder = tmp_path / round_name
    out = folder / site
    out.mkdir(parents=True)
    archive = out / (tag + ".npz")
    fields = dict(obs=candidate, clock=check.CLOCK)
    if round_name == "confirm":
        fields.update(physical_parameters=params * q, multipliers=q)
    np.savez(archive, **fields)
    timing = dict(cpu_s=1.0, wall_s=1.5)
    history = [dict(cost=3.0, cpu_s=0.1, wall_s=0.2), dict(cost=2.0, cpu_s=0.2, wall_s=0.3)]
    evaluation = transfer.sum_times([transfer.duration(h) for h in history])
    diagnostics = dict(
        q=q.tolist(),
        history=history,
        cost=2.0,
        executions=2,
        residual_requests=2,
        jacobian_requests=2,
        status=1,
        evaluation_cpu_s=evaluation["cpu_s"],
        **timing,
    )
    error = (q / expected - 1) * 100
    b = transfer.physical(base, truth, clean, sigma)
    f = transfer.physical(candidate, truth, clean, sigma)
    noisy, _ = transfer.objective(candidate, observed, sigma)
    raw = dict(
        status="ok",
        arm=arm,
        noise=noise,
        seed=actual_seed,
        reference=reference,
        expected=expected.tolist(),
        diagnostics=diagnostics,
        physical_parameters=(q * params).tolist(),
        relative_error_percent=error.tolist(),
        observations=observed.tolist(),
        sigma=sigma.tolist(),
        replay_cost=timing,
        baseline_physical=b,
        fitted_physical=f,
        fitted_physical_noisy_cost=noisy,
        archive=sha(archive),
    )
    audit = dict(
        site=site,
        tag=tag,
        arm=arm,
        noise=noise,
        status="ok",
        expected=expected.tolist(),
        q=q.tolist(),
        physical_parameters=(q * params).tolist(),
        relative_parameter_error=error.tolist(),
        baseline=b,
        fitted=f,
        fitted_noisy_cost=noisy,
        archive=raw["archive"],
        reference=reference,
        replay=timing,
        delta=f["objective"] - b["objective"],
        relative_delta_percent=None
        if b["objective"] == 0
        else (f["objective"] - b["objective"]) / b["objective"] * 100,
        loss_ratio=None if b["objective"] == 0 else f["objective"] / b["objective"],
        improvement=None if control else transfer.direction(b["objective"], f["objective"]),
        solver=dict(
            executions=2,
            residual_requests=2,
            jacobian_requests=2,
            status=1,
            evaluation=evaluation,
            optimizer=timing,
            initial_cost=3.0,
            final_cost=2.0,
        ),
    )
    entry = dict(**origin, baseline=params.tolist(), base_reference=base_reference, results={tag: raw})
    method = dict(record=dict(sites={site: entry}), rows={(site, tag): audit}, folder=folder)
    args = SimpleNamespace(round=round_name)
    return method, args, row, arm, noise, arrays, origin, params, plan, seed


@pytest.mark.parametrize("round_name", ["first", "confirm"])
def test_successful_replay_both_archive_schemas(tmp_path, round_name, monkeypatch):
    args = synthetic(tmp_path, round_name, noise=1)
    decide_called = []
    original_decide = check.decide
    score_fn = check.scientifically_score

    def decide(*values):
        assert len(values) == 4 and all(np.shape(x) == (78,) for x in values)
        decide_called.append(True)
        return original_decide(*values)

    def score(*values):
        assert decide_called
        return score_fn(*values)

    monkeypatch.setattr(check, "decide", decide)
    monkeypatch.setattr(check, "scientifically_score", score)
    result = check.target(*args)
    assert result["decision"]["accepted"] is True
    assert result["original"] == result["selected"]
    assert result["original"]["objective"] == 0
    assert result["parameters_selected"] == result["parameters_original"]
    assert result["cost"]["six_year_candidate_replay"]["cpu_s"] == 1
    assert result["cost"]["actual_calls"] == 2
    assert result["full_six_year"]["selected"]["days"] == 2190
    json.dumps(result, allow_nan=False)


def test_rejected_benefit_control_and_missing_denominator(tmp_path):
    benefit = check.target(*synthetic(tmp_path / "benefit", "first", base_factor=1.0005))
    control = check.target(*synthetic(tmp_path / "control", "confirm", control=True))
    assert benefit["decision"]["accepted"] is False and benefit["rejected_beneficial"] is True
    assert control["decision"]["accepted"] is False and control["blocked_degradation"] is True
    assert control["selected"]["objective"] == 0
    assert control["parameters_selected"] == control["parameters_base"]
    assert benefit["selected"] == benefit["baseline"]
    missing = dict(
        site="missing", tag=benefit["tag"], arm=benefit["arm"], noise=0, status="failed", decision=None, cost={}
    )
    result = check.groups([benefit, control, missing])
    changed = result["changed"]["all"]
    assert changed["planned_targets"] == 2 and changed["successful"] == 1 and changed["rejected_beneficial"] == 1
    assert changed["cost"]["optimizer"]["recorded"] == 1
    assert result["no_change"]["all"]["blocked_degradation"] == 1
    assert result["all"]["all"]["retained_original_parameters"] == 2
    assert result["all"]["all"]["cost"]["six_year_candidate_replay"]["wall_s"] == 3
    pairs = check.paired([benefit, control, missing], [benefit, control, missing])
    assert pairs["stations"]["missing"]["changed"]["all"]["common"] == 0
    assert pairs["equal_site_medians"]["changed"]["all"]["expected_sites"] == 2
    assert pairs["equal_site_medians"]["changed"]["all"]["complete_sites"] == 1
    json.dumps(result, allow_nan=False)
    json.dumps(pairs, allow_nan=False)


def test_reject_tampered_audit_or_archive_and_retain_failed_work(tmp_path):
    args = synthetic(tmp_path, "confirm")
    method, _, row, arm, noise, *_ = args
    key = row["site"], f"{arm}-noise{noise}"
    audit = method["rows"][key]
    original_audit = copy.deepcopy(audit)
    audit["fitted"] = copy.deepcopy(audit["fitted"])
    audit["fitted"]["later"]["metrics"]["GPP"]["daily_rmse"] += 1
    with pytest.raises(ValueError):
        check.target(*args)
    method["rows"][key] = original_audit
    raw = check.original_target(method, *key)
    archive = method["folder"] / key[0] / (key[1] + ".npz")
    with np.load(archive) as z:
        contents = {name: z[name] for name in z.files}
    contents["clock"][0] += 1
    np.savez(archive, **contents)
    with pytest.raises(ValueError, match="SHA-256"):
        check.target(*args)
    raw["archive"] = original_audit["archive"] = sha(archive)
    with pytest.raises(AssertionError):
        check.target(*args)
    raw["status"] = original_audit["status"] = "failed"
    raw["reason"] = original_audit["reason"] = "synthetic failure"
    original_audit["failed_optimizer"] = original_audit.pop("solver")
    result = check.target(*args)
    assert result["decision"] is None and result["status"] == "failed"
    assert result["cost"]["actual_calls"] == 2
    assert "six_year_candidate_replay" not in result["cost"]


def test_completed_receipt_required(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    record = dict(
        complete=True,
        contract={"a": 1},
        physics=check.confirm_protocol.PHYSICS,
        channels=list(inverse.CHANNELS),
        parameter_names=list(check.PARAMS),
        runtime=dict(backend="cpu", x64=True),
        cpu_s=2.0,
        wall_s=3.0,
        peak_mib=4.0,
    )
    write(folder / "run.json", record)
    digest = sha(folder / "run.json")
    block = dict(
        run=digest, contract=record["contract"], run_time=dict(cpu_s=2.0, wall_s=3.0), run_peak_mib=4.0, experiments=[]
    )
    with pytest.raises(FileNotFoundError):
        check.completed(folder, block, "test")
    write(folder / "complete.json", dict(run=digest, group="test"))
    assert check.completed(folder, block, "test")["digest"] == digest
    with pytest.raises(ValueError):
        check.completed(folder, block, "confirm")
    record["complete"] = False
    write(folder / "run.json", record)
    with pytest.raises(ValueError, match="SHA-256"):
        check.completed(folder, block, "test")
