from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import confirm_inverse, error_metric
from research.monthly_coarse_graining import confirm_protocol as protocol
from research.monthly_coarse_graining import confirm_summary as audit
from research.monthly_coarse_graining import daily_inverse as inverse
from research.monthly_coarse_graining import shared_transfer as transfer
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def synthetic(arm="mix2", noise=1, method="main"):
    trial = protocol.trial(7)
    params = np.array([60.0, 0.01, 0.4, 20.0])
    expected = np.asarray(trial["multipliers"][arm])
    q = expected * np.array([1.01, 1.0, 1.0, 1.0])
    truth = np.tile(np.arange(1.0, 7.0), (transfer.CHECK, 1))
    base = truth.copy() if arm == "base" else truth * 1.1
    actual = truth * 1.01
    clean = transfer.project(truth[: transfer.DAYS])
    sigma = inverse.normalize(clean)
    seed = trial["seeds"][arm]
    observed = clean + np.random.default_rng(seed).normal(size=clean.shape) * sigma * noise
    p = observed + 0.5 * sigma
    residual = (p - observed) / sigma
    j = np.zeros((78, 4))
    j[:4] = np.diag([5.0, 4.0, 3.0, 2.0])
    entry = dict(initial_projection=p.tolist(), initial_jacobian=(j * sigma[:, None]).tolist())
    lower = np.diag(np.linspace(1.0, 2.0, 78))
    if method == "metric":
        residual = np.linalg.solve(lower, residual)
        j = np.linalg.solve(lower, j)
    diagnostic = inverse.condition(j)
    penalty = 0.0 if method == "main" else float(np.sum(((q - 1) / error_metric.PRIOR) ** 2) / 2)
    history = [
        dict(
            q=np.ones(4).tolist(),
            cost=float(residual @ residual / 2),
            grad_inf=float(abs(j.T @ residual).max()),
            diagnostic=diagnostic,
            cpu_s=0.1,
            wall_s=0.2,
        ),
        dict(q=q.tolist(), cost=penalty + 0.1, grad_inf=0.1, diagnostic=diagnostic, cpu_s=0.1, wall_s=0.2),
    ]
    row = dict(
        arm=arm,
        noise=noise,
        seed=seed,
        observations=observed.tolist(),
        sigma=sigma.tolist(),
        expected=expected.tolist(),
        physical_parameters=(params * q).tolist(),
        relative_error_percent=((q / expected - 1) * 100).tolist(),
        baseline_physical=transfer.physical(base, truth, clean, sigma),
        fitted_physical=transfer.physical(actual, truth, clean, sigma),
        fitted_physical_noisy_cost=transfer.objective(actual, observed, sigma)[0],
        diagnostics=dict(
            q=q.tolist(),
            cost=penalty + 0.1,
            status=2,
            message="termination",
            optimality=0.1,
            at_bound=[0] * 4,
            residual_requests=2,
            jacobian_requests=2,
            executions=2,
            history=history,
            evaluation_cpu_s=0.2,
            cpu_s=0.3,
            wall_s=0.5,
        ),
        replay_cost=dict(cpu_s=1.0, wall_s=1.1),
        archive="synthetic",
        reference={"report": "same"},
    )
    return entry, row, trial, arm, noise, params, base, truth, actual, method, lower if method == "metric" else None


def test_new_site_specific_directions_noise_and_internal_metric():
    a = audit.evaluate(*synthetic())
    b = audit.evaluate(*synthetic(method="metric"))
    assert a["fitted"] == b["fitted"]
    assert a["improvement"] == "improved"
    assert a["solver"]["prior_penalty"] == 0
    assert b["solver"]["prior_penalty"] > 0
    args = list(synthetic("mix4", 0))
    assert args[1]["seed"] == args[2]["seeds"]["mix4"]
    audit.evaluate(*args)
    altered = deepcopy(args)
    altered[1]["seed"] += 1
    with pytest.raises(ValueError, match="confirmation target identity"):
        audit.evaluate(*altered)
    altered = deepcopy(args)
    altered[1]["expected"][0] = 1.0
    with pytest.raises(AssertionError):
        audit.evaluate(*altered)


def test_true_no_change_loss_and_deviation_are_separate():
    row = dict(
        site="s", tag="base-noise1", arm="base", noise=1, status="ok", **audit.evaluate(*synthetic("base", 1, "metric"))
    )
    assert row["baseline"]["objective"] == 0 and row["loss_ratio"] is None
    assert row["improvement"] is None
    s = audit.zero_summary([row])
    assert "improvement" not in s and "loss_ratio" not in s
    assert s["successful"] == 1 and s["fitted_physical_loss"]["median"] > 0
    assert np.isclose(s["max_parameter_deviation_percent"]["median"], 1)


def test_replay_exact_four_fields_and_returned_parameters(tmp_path):
    clock = 35040 + 48 * np.arange(1, 4)
    q = np.array([0.9, 1.1, 1.05, 0.95])
    actual = q * np.arange(1.0, 5.0)
    path = tmp_path / "trial.npz"
    np.savez(path, obs=np.ones((3, 6)), clock=clock, physical_parameters=actual, multipliers=q)
    digest = sha(path)
    expected = dict(physical_parameters=actual, multipliers=q)
    assert audit.read_daily(path, digest, replay=expected, clock=clock).shape == (3, 6)
    with pytest.raises(AssertionError):
        audit.read_daily(path, digest, replay=dict(expected, multipliers=q + 0.01), clock=clock)
    with pytest.raises(AssertionError):
        audit.read_daily(path, digest, replay=expected, clock=clock + 1)
    with pytest.raises(ValueError):
        audit.read_daily(path, "invalid digest", replay=expected, clock=clock)
    np.savez(path, obs=np.ones((3, 6)), clock=clock, physical_parameters=actual, multipliers=q, extra=np.ones(1))
    with pytest.raises(ValueError, match="confirmation replay schema"):
        audit.read_daily(path, sha(path), replay=expected, clock=clock)


def test_median_difference_uses_eight_paired_targets_and_keeps_partial_station():
    pairs = []
    first = [1.0, 2.0, 3.0, 4.0, 50.0, 60.0, 70.0, 80.0]
    weighted = [0.5, 1.0, 2.0, 3.0, 1.0, 100.0, 200.0, 300.0]
    for site in ("a", "b"):
        for i, (x, y) in enumerate(zip(first, weighted, strict=True)):
            pairs.append(
                dict(
                    site=site,
                    tag=f"mix{i // 2 + 1}-noise{i % 2}",
                    main_status="ok",
                    extra_status="failed" if site == "b" and i == 7 else "ok",
                    main_loss=x,
                    extra_loss=y,
                )
            )
    result = audit.site_medians(pairs, ["a", "b"], 8)
    expected = float(np.median(weighted) - np.median(first))
    assert result["sites"][0]["difference"] == expected
    assert result["complete_sites"] == result["partial_sites"] == 1
    assert result["sites"][1]["paired"] == 7
    assert sum(result[k] for k in ("metric_lower", "main_lower", "equivalent")) == 1
    assert result["full_site_median_difference"]["n"] == 1


def test_paired_changed_and_no_change_groups_do_not_share_denominator():
    rows, raw = {"main": [], "metric": []}, {"main": {}, "metric": {}}
    for arm in protocol.ARMS:
        for noise in (0, 1):
            tag = f"{arm}-noise{noise}"
            for method in ("main", "metric"):
                inputs = synthetic(arm, noise, method)
                raw[method][tag] = inputs[1]
                result = dict(site="a", tag=tag, arm=arm, noise=noise, status="ok", **audit.evaluate(*inputs))
                if method == "metric" and tag == "mix4-noise1":
                    result = dict(site="a", tag=tag, arm=arm, noise=noise, status="failed")
                rows[method].append(result)
    primary, weighted = [dict(cpu=18, runtime={}, sites={"a": {"results": raw[k]}}) for k in ("main", "metric")]
    changed = audit.pair_changed(rows["main"], rows["metric"], primary, weighted, ["a"])
    null = audit.pair_zero(rows["main"], rows["metric"], ["a"], True)
    assert changed["target_statistics"]["all"]["counts"]["expected"] == 8
    assert changed["target_statistics"]["all"]["counts"]["paired"] == 7
    assert changed["station_medians"]["all"]["complete_sites"] == 0
    assert changed["station_medians"]["noise"]["noise0"]["complete_sites"] == 1
    assert null["statistics"]["all"]["expected"] == null["statistics"]["all"]["paired"] == 2


def test_later_degradation_counts_absolute_percent_and_rmse_separately():
    before = dict(later=dict(metrics={k: dict(percent=2.0, daily_rmse=0.5) for k in transfer.OBS}))
    after = deepcopy(before)
    after["later"]["metrics"]["GPP"].update(percent=-3.0, daily_rmse=0.4)
    after["later"]["metrics"]["NPP"].update(percent=None, daily_rmse=0.6)
    out = audit.conditional_degradation([("site", "mix1-noise0", before, after)])
    assert out["fitting_improved"] == 1
    assert out["fields"]["GPP"]["absolute_percent"]["degraded"] == 1
    assert out["fields"]["GPP"]["daily_rmse"]["degraded"] == 0
    assert out["fields"]["NPP"]["absolute_percent"]["tested"] == 0
    assert out["fields"]["NPP"]["daily_rmse"]["degraded"] == 1


def test_run_receipt_binds_contract_and_complete_target_denominator(tmp_path, monkeypatch):
    tags = [f"{arm}-noise{noise}" for arm in protocol.ARMS for noise in (0, 1)]
    contract = dict(
        method="main",
        selection=confirm_inverse.SELECTION,
        roster=dict(rows=[dict(site="a", status="admitted")]),
        tags=tags,
    )
    monkeypatch.setattr(confirm_inverse, "contract", lambda args, physics: contract)
    record = dict(
        complete=True,
        physics=protocol.PHYSICS,
        runtime=dict(backend="cpu", x64=True),
        parameter_names=transfer.PARAMS,
        channels=inverse.CHANNELS,
        contract=contract,
        cpu=18,
        sites=dict(a=dict(status="partial", results={tag: dict(status="failed", reason="synthetic") for tag in tags})),
    )

    def save():
        write(tmp_path / "run.json", record)
        write(tmp_path / "complete.json", dict(run=sha(tmp_path / "run.json"), group="confirm"))

    args = SimpleNamespace(
        root=tmp_path, panel=tmp_path, training_panel=tmp_path, fit=tmp_path, freeze=tmp_path, metric=tmp_path
    )
    save()
    assert audit.read_run(args, tmp_path, "main")[0]["complete"]
    record["sites"]["a"]["results"].pop(tags[-1])
    save()
    with pytest.raises(ValueError, match="complete target order"):
        audit.read_run(args, tmp_path, "main")


def test_confirmation_contract_only_changes_estimator_and_cpu():
    trial = protocol.trial(0)
    plan = dict(
        trials={"a": trial},
        protocol="protocol",
        freeze=protocol.FREEZE,
        moment=protocol.MOMENT,
        weights=protocol.WEIGHTS,
        prior=error_metric.PRIOR.tolist(),
        bounds=[inverse.LOWER.tolist(), inverse.UPPER.tolist()],
        budget=40,
        calibration_days=1095,
        days=2190,
        noise=[0, 1],
        groups={"confirm": ["a"]},
    )
    a = dict(
        trials=plan["trials"],
        protocol=plan["protocol"],
        freeze=plan["freeze"],
        metric=plan["moment"],
        candidate=dict(fit=dict(weights=plan["weights"], step=730)),
        selection=confirm_inverse.SELECTION,
        method="main",
        prior=None,
        cpu=18,
        bounds=plan["bounds"],
        budget=40,
        days=1095,
        check_days=2190,
        tags=[f"{arm}-noise{noise}" for arm in protocol.ARMS for noise in (0, 1)],
        roster=dict(rows=[dict(site="a")]),
    )
    b = dict(a, method="metric", prior=plan["prior"], cpu=20)
    main = dict(contract=a, runtime=dict(source_sha256="physics"))
    metric = dict(contract=b, runtime=dict(source_sha256="physics"))
    assert audit.common_contract(main, metric, plan, confirm_inverse.SELECTION) == a
    altered = deepcopy(metric)
    altered["contract"]["trials"]["a"]["seeds"]["mix4"] += 1
    with pytest.raises(ValueError, match="different confirmation operands"):
        audit.common_contract(main, altered, plan, confirm_inverse.SELECTION)


def test_completed_prefix_of_failed_physical_site_is_hashed(tmp_path):
    site = "mock"
    folder = tmp_path / "labels" / site
    folder.mkdir(parents=True)
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    trial = protocol.trial(2)
    params = np.array([60.0, 0.01, 0.4, 20.0])
    label = folder / "base.npz"
    np.savez(label, obs=np.ones((transfer.CHECK, 6)), clock=audit.CLOCK)
    digest = sha(label)
    write(receipts / f"{site}.json", dict(checks=dict(parameters=params.tolist())))
    write(
        folder / "run.json",
        dict(
            origin=dict(case="case"),
            multipliers=trial["multipliers"],
            arms=dict(base=dict(sha=digest, multipliers=trial["multipliers"]["base"], parameters=params.tolist())),
        ),
    )
    row = dict(
        site=site,
        status="failed",
        case="case",
        case_receipt=sha(receipts / f"{site}.json"),
        run=sha(folder / "run.json"),
        arms=dict(base=digest),
    )
    values, _, _ = audit.site_labels(tmp_path, row, trial)
    assert list(values) == ["base"] and values["base"].shape == (transfer.CHECK, 6)
    np.savez(label, obs=np.zeros((transfer.CHECK, 6)), clock=audit.CLOCK)
    with pytest.raises(ValueError):
        audit.site_labels(tmp_path, row, trial)
