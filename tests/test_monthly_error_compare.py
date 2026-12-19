from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import daily_fit, daily_inverse, error_inverse, error_metric
from research.monthly_coarse_graining import error_compare as audit
from research.monthly_coarse_graining import shared_transfer as transfer
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.daily_labels import ARMS
from research.monthly_coarse_graining.fit_horizon import write
from research.monthly_coarse_graining.fit_water import scripts


def trial(method, physical_scale=1.01):
    arm, noise, seed = "mixed_lo", 1.0, 17
    params = np.array([60.0, 0.01, 0.4, 20.0])
    q = np.asarray(ARMS[arm]) * np.array([1.01, 1.0, 1.0, 1.0])
    truth = np.tile(np.arange(1.0, 7.0), (transfer.CHECK, 1))
    base, actual = truth * 1.1, truth * physical_scale
    clean = transfer.project(truth[: transfer.DAYS])
    sigma = daily_inverse.normalize(clean)
    observed = clean + np.random.default_rng(seed).normal(size=clean.shape) * sigma
    projection = transfer.project(base[: transfer.DAYS]) if method == "physical" else observed + 0.5 * sigma
    residual = (projection - observed) / sigma
    j = np.zeros((78, 4))
    j[:4] = np.diag([5.0, 4.0, 3.0, 2.0])
    entry = dict(initial_projection=projection.tolist(), initial_jacobian=(j * sigma[:, None]).tolist())
    lower = np.diag(np.linspace(1.0, 2.0, 78)) + np.diag(np.full(77, 0.1), -1)
    if method == "metric":
        residual = np.linalg.solve(lower, residual)
        j = np.linalg.solve(lower, j)
    prior = 0.0 if method == "physical" else float(np.sum(((q - 1) / error_metric.PRIOR) ** 2) / 2)
    diagnostic = daily_inverse.condition(j)
    history = [
        dict(
            q=np.ones(4).tolist(),
            cost=float(residual @ residual / 2),
            grad_inf=float(abs(j.T @ residual).max()),
            diagnostic=diagnostic,
            cpu_s=0.1,
            wall_s=0.2,
        ),
        dict(q=q.tolist(), cost=prior + 0.1, grad_inf=0.1, diagnostic=diagnostic, cpu_s=0.1, wall_s=0.2),
    ]
    result = dict(
        expected=list(ARMS[arm]),
        physical_parameters=(q * params).tolist(),
        relative_error_percent=((q / ARMS[arm] - 1) * 100).tolist(),
        observations=observed.tolist(),
        sigma=sigma.tolist(),
        arm=arm,
        noise=noise,
        seed=seed,
        diagnostics=dict(
            q=q.tolist(),
            cost=prior + 0.1,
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
        baseline_physical=transfer.physical(base, truth, clean, sigma),
        fitted_physical=transfer.physical(actual, truth, clean, sigma),
        fitted_physical_noisy_cost=transfer.objective(actual, observed, sigma)[0],
        replay_cost=dict(cpu_s=1.0, wall_s=1.1),
        archive="synthetic",
        reference=dict(report="same"),
    )
    return entry, result, arm, noise, seed, params, base, truth, actual, method, lower if method == "metric" else None


def test_internal_metric_and_prior_keep_common_physical_score():
    plain = audit.audit_supplement(*trial("physical"))
    prior = audit.audit_supplement(*trial("prior"))
    metric = audit.audit_supplement(*trial("metric"))
    assert plain["fitted"] == prior["fitted"] == metric["fitted"]
    assert plain["solver"]["prior_penalty"] == 0
    assert prior["solver"]["prior_penalty"] == metric["solver"]["prior_penalty"] > 0
    assert np.isclose(metric["solver"]["internal_data_term"], 0.1)
    assert metric["solver"]["condition_initial"]["condition"] != prior["solver"]["condition_initial"]["condition"]
    altered = list(trial("metric"))
    altered[-1] = np.eye(78)
    with pytest.raises(ValueError):
        audit.audit_supplement(*altered)
    altered = list(trial("prior"))
    altered[1]["diagnostics"]["history"][-1]["cost"] = 0.0
    altered[1]["diagnostics"]["cost"] = 0.0
    with pytest.raises(ValueError, match="negative internal data term"):
        audit.audit_supplement(*altered)


def test_pairs_compare_original_physical_loss_and_keep_missing():
    a = dict(
        site="a",
        tag="mixed_lo-noise1",
        arm="mixed_lo",
        noise=1.0,
        status="ok",
        **audit.audit_supplement(*trial("physical")),
    )
    b = dict(
        site="a",
        tag="mixed_lo-noise1",
        arm="mixed_lo",
        noise=1.0,
        status="ok",
        **audit.audit_supplement(*trial("metric")),
    )
    c = dict(site="b", tag=a["tag"], arm=a["arm"], noise=1.0, status="failed")
    pair = audit.compare_pair(a, b)
    other = audit.compare_pair(dict(a, site="b"), c)
    assert pair["comparison"] == "same"
    assert "internal_data_term" not in pair
    summary = audit.paired_summary([pair, other], False)
    assert summary["counts"] == dict(expected=2, paired=1, main_only=1, extra_only=0, neither=0)
    assert summary["physical_loss"] == dict(improved=0, same=1, degraded=0)
    assert summary["timing"]["optimizer"]["extra_over_main_cpu"] is None
    assert audit.paired_summary([pair], True)["timing"]["optimizer"]["extra_over_main_cpu"] == 1
    joint = audit.common_intersection(
        dict(scope=["a", "b"], experiments=[a, dict(a, site="b")]),
        {"metric": dict(scope=["a", "b"], experiments=[b, c]), "physical": dict(scope=["a"], experiments=[b])},
    )
    assert joint["scheduled_sites"] == ["a"] and joint["expected"] == joint["common_success"] == 1


def selected_roster():
    return dict(
        group="test",
        prefix=None,
        rows=[
            dict(site="excluded", status="excluded", reason="outside domain"),
            dict(site="first", status="admitted"),
            dict(site="second", status="admitted"),
            dict(site="third", status="admitted"),
        ],
    )


def test_physical_scope_remains_first_two_admitted(tmp_path, monkeypatch):
    roster = selected_roster()
    tags = [f"{a}-noise{n}" for a in daily_inverse.HOLDOUTS for n in (0, 1)]
    u = dict(group="test", roster=roster, tags=tags, seed=17)
    record = dict(contract={}, sites={"first": dict(results={tags[0]: dict(status="failed", reason="mock")})})

    def forbidden(*args):
        raise AssertionError("no science archive should be read")

    monkeypatch.setattr(transfer, "case_and_labels", forbidden)
    rows, _, scope = audit.outcomes(tmp_path, "physical", record, u, tmp_path, tmp_path, None)
    assert scope == ["first", "second"]
    assert sum(r["status"] == "not_scheduled" for r in rows) == 4
    assert sum(r["status"] == "physical_unavailable" for r in rows) == 4
    assert sum(r["status"] == "failed" for r in rows) == 1
    assert sum(r["status"] == "missing" for r in rows) == 7


def test_supplement_receipt_binds_frozen_scope_and_prior(tmp_path):
    main = dict(
        candidate={"backend": "daily"},
        freeze="frozen",
        roster=selected_roster(),
        limit=40,
        days=1095,
        check_days=2190,
        seed=20261219,
        tags=[f"{a}-noise{n}" for a in daily_inverse.HOLDOUTS for n in (0, 1)],
        fit_path="fit",
        panel="panel",
    )
    c = dict(
        method="physical",
        winner="chosen",
        candidate=main["candidate"],
        freeze="frozen",
        roster=main["roster"],
        metric="moment",
        source=scripts(error_inverse.SOURCES),
        sites=["first", "second"],
        budget=40,
        days=1095,
        check_days=2190,
        seed=main["seed"],
        tags=main["tags"],
        fit="fit",
        panel="panel",
        prior=None,
        bounds=[daily_inverse.LOWER.tolist(), daily_inverse.UPPER.tolist()],
        cpu=18,
    )
    runtime = dict(source_sha256="physics-package")
    r = dict(
        contract=c,
        complete=True,
        parameter_names=transfer.PARAMS,
        channels=daily_inverse.CHANNELS,
        physics="physical-tree",
        runtime=runtime,
        cpu=18,
        sites={},
    )

    def save():
        write(tmp_path / "run.json", r)
        write(tmp_path / "complete.json", dict(run=sha(tmp_path / "run.json"), group="test"))

    save()
    assert audit.supplement_contract(tmp_path, "physical", main, "chosen", "moment", r)[0]["complete"]
    c["sites"] = ["first", "third"]
    save()
    with pytest.raises(ValueError, match="fixed supplementary scope"):
        audit.supplement_contract(tmp_path, "physical", main, "chosen", "moment", r)


def test_rebuild_actual_training_residual_second_moment(tmp_path, monkeypatch):
    panel, training, folder = tmp_path / "panel", tmp_path / "train", tmp_path / "error"
    for p in (panel / "labels" / "one", training / "one", folder):
        p.mkdir(parents=True)
    clock = 35040 + 48 * np.arange(1, transfer.CHECK + 1)
    truth = np.tile(np.arange(1.0, 7.0), (transfer.CHECK, 1))
    row = dict(site="one", status="admitted", arms={})
    forecast = dict(status="ok", arms={})
    residuals = []
    for i, arm in enumerate(daily_fit.FIT_ARMS):
        label = panel / "labels" / "one" / f"{arm}.npz"
        pred = training / "one" / f"{arm}.npz"
        predicted = truth * (1 + 0.01 * (i + 1))
        np.savez(label, obs=truth, clock=clock)
        np.savez(pred, obs=predicted, clock=clock)
        row["arms"][arm] = sha(label)
        forecast["arms"][arm] = dict(status="ok", daily=sha(pred))
        clean = transfer.project(truth[: transfer.DAYS])
        residuals.append((transfer.project(predicted[: transfer.DAYS]) - clean) / daily_inverse.normalize(clean))
    x = np.stack([residuals])
    cov, factor = audit.rebuild_moment(x)
    np.savez(folder / "error.npz", residuals=x, covariance=cov, factor=factor)
    record = dict(
        winner="chosen",
        training="training-hash",
        command=["--training", str(training)],
        sites=["one"],
        excluded={"two": "failed"},
        archive=sha(folder / "error.npz"),
        prior=error_metric.PRIOR.tolist(),
        trace=float(np.trace(cov)),
        diagonal=np.diag(cov).tolist(),
        eigenvalues=np.linalg.eigvalsh(cov).tolist(),
        mean=x.mean((0, 1)).tolist(),
    )
    write(folder / "run.json", record)
    key = {"backend": "daily"}
    train = dict(
        candidate=key,
        roster=dict(rows=[row, dict(site="two", status="failed")]),
        sites={"one": forecast, "two": dict(status="failed")},
    )
    monkeypatch.setattr(error_metric, "load", lambda *args: (factor, sha(folder / "run.json")))
    monkeypatch.setattr(error_metric, "training_report", lambda *args: (train, "training-hash"))
    observed, proof = audit.check_moment(folder, panel, tmp_path / "fit", "frozen", key, "chosen")
    np.testing.assert_array_equal(observed, factor)
    assert proof["sites"] == ["one"] and proof["excluded"] == {"two": "failed"}
    changed = deepcopy(record)
    changed["mean"][0] += 1
    write(folder / "run.json", changed)
    with pytest.raises(ValueError):
        audit.check_moment(folder, panel, tmp_path / "fit", "frozen", key, "chosen")


def test_winner_uses_authorized_first_candidate(tmp_path):
    key = {"backend": "daily"}
    plan = dict(
        decision=dict(winner="chosen"), validation={"chosen": dict(candidate=key)}, names=["chosen"], authorized=[key]
    )
    path = tmp_path / "frozen.json"
    write(path, plan)
    assert audit.frozen_winner(SimpleNamespace(freeze=path), dict(freeze=sha(path), candidate=key)) == ("chosen", key)
    with pytest.raises(ValueError):
        audit.frozen_winner(SimpleNamespace(freeze=path), dict(freeze=sha(path), candidate={"backend": "rooted"}))
