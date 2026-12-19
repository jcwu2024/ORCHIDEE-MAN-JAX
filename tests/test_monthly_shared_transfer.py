import copy
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import daily_inverse as inverse
from research.monthly_coarse_graining import shared_transfer as audit
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.daily_labels import ARMS
from research.monthly_coarse_graining.fit_horizon import write


def synthetic(noise=1.0, *, good=True, status=2):
    arm, seed = "mixed_lo", 17
    params = np.array([60.0, 0.01, 0.4, 20.0])
    q = np.asarray(ARMS[arm]) * np.array([1.01, 1.0, 1.0, 1.0])
    truth = np.tile(np.arange(1.0, 7.0), (audit.CHECK, 1))
    base = truth * 1.1
    actual = truth * (1.01 if good else 1.2)
    clean = audit.project(truth[: audit.DAYS])
    sigma = inverse.normalize(clean)
    y = clean + np.random.default_rng(seed).normal(size=clean.shape) * sigma * noise
    projection = y + sigma * 0.5
    j = np.zeros((78, 4))
    j[:4] = np.diag([5.0, 4.0, 3.0, 2.0])
    jac = j * sigma[:, None]
    diagnostic = inverse.condition(j)
    history = [
        dict(q=np.ones(4).tolist(), cost=78 * 0.5**2 / 2, grad_inf=2.5, diagnostic=diagnostic, cpu_s=0.1, wall_s=0.2),
        dict(q=q.tolist(), cost=0.25, grad_inf=0.1, diagnostic=diagnostic, cpu_s=0.1, wall_s=0.2),
        dict(q=(q + 0.01).tolist(), cost=0.5, grad_inf=0.2, diagnostic=diagnostic, cpu_s=0.1, wall_s=0.2),
    ]
    entry = dict(initial_projection=projection.tolist(), initial_jacobian=jac.tolist())
    row = dict(
        arm=arm,
        noise=noise,
        seed=seed,
        expected=list(ARMS[arm]),
        physical_parameters=(q * params).tolist(),
        relative_error_percent=((q / ARMS[arm] - 1) * 100).tolist(),
        observations=y.tolist(),
        sigma=sigma.tolist(),
        baseline_physical=audit.physical(base, truth, clean, sigma),
        fitted_physical=audit.physical(actual, truth, clean, sigma),
        fitted_physical_noisy_cost=audit.objective(actual, y, sigma)[0],
        diagnostics=dict(
            q=q.tolist(),
            cost=0.25,
            status=status,
            message="termination",
            optimality=0.1,
            at_bound=[0] * 4,
            jacobian_requests=2,
            residual_requests=3,
            executions=3,
            history=history,
            evaluation_cpu_s=0.3,
            cpu_s=0.4,
            wall_s=0.8,
        ),
        replay_cost=dict(cpu_s=1.0, wall_s=1.5),
        archive="mock_archive",
        reference={},
    )
    return entry, row, arm, noise, seed, params, base, truth, actual, 3


def test_no_leap_projection_and_observation_dimensions():
    day = np.arange(365, dtype=float)
    x = np.column_stack((day, day, day * 2, day * 3, day * 4, day * 5))
    first, second = audit.project(np.concatenate((x, x + 1))).reshape(2, 26)
    assert first[0] == 15
    assert first[1] == 44.5
    assert first[13] == 44.5 * 9
    assert first[-2] == 728 and first[-1] == 1092
    assert second[0] == first[0] + 1 and second[-2] == first[-2] + 1
    with pytest.raises(ValueError):
        audit.project(x[:-1])


def test_reconstruct_noise_replay_and_actual_accepted_history():
    args = list(synthetic())
    checked = audit.evaluate(*args)
    assert checked["improvement"] == "improved"
    assert checked["solver"]["returned_history_index"] == 1
    assert checked["solver"]["last_history_index"] == 2
    assert checked["solver"]["executions"] == 3
    assert checked["solver"]["condition_final"]["condition"] == 2.5
    for name in ("observations", "sigma", "physical_parameters"):
        altered = copy.deepcopy(args)
        altered[1][name][0] *= 2
        with pytest.raises(AssertionError):
            audit.evaluate(*altered)
    altered = copy.deepcopy(args)
    altered[1]["fitted_physical"]["objective"] += 1
    with pytest.raises(ValueError):
        audit.evaluate(*altered)
    altered = copy.deepcopy(args)
    altered[1]["diagnostics"]["executions"] = 2
    with pytest.raises(ValueError):
        audit.evaluate(*altered)


def test_rank_deficient_jacobian_keeps_null_condition():
    j = np.zeros((78, 4))
    j[:2, :2] = np.diag([3.0, 2.0])
    result = inverse.condition(j)
    assert audit.condition(result) == dict(rank=2, condition=None)
    result["condition"] = 1e6
    with pytest.raises(ValueError):
        audit.condition(result)


def test_summaries_preserve_denominators_and_termination_status():
    good = dict(
        site="a", tag="mixed_lo-noise0", arm="mixed_lo", noise=0.0, status="ok", **audit.evaluate(*synthetic(0.0))
    )
    bad = dict(
        site="a",
        tag="mixed_lo-noise1",
        arm="mixed_lo",
        noise=1.0,
        status="ok",
        **audit.evaluate(*synthetic(1.0, good=False, status=0)),
    )
    rows = [good, bad]
    for site, statuses in (("b", ("failed", "missing")), ("c", ("physical_unavailable",) * 2)):
        rows.extend(
            dict(site=site, tag=f"mixed_lo-noise{n}", arm="mixed_lo", noise=float(n), status=s)
            for n, s in enumerate(statuses)
        )
    groups = audit.groups(rows, dict(noise=[0.0, 1.0], arms=["mixed_lo"], tags=["mixed_lo-noise0", "mixed_lo-noise1"]))
    total = groups["all"]
    assert total["scheduled_sites"] == 3 and total["admitted_sites"] == 2
    assert total["expected"] == 4 and total["attempted"] == 3 and total["successful"] == 2
    assert total["failed"] == total["missing"] == total["physical_unavailable_sites"] == 1
    assert total["complete_sites"] == 1
    assert total["improvement"] == dict(improved=1, same=0, degraded=1)
    assert total["solver"]["positive_termination"] == total["solver"]["budget_exhausted"] == 1
    assert total["solver"]["total_actual_calls"] == 6
    assert total["equal_site_medians"]["fit"]["n"] == total["equal_site_medians"]["fit"]["missing"] == 1
    assert groups["noise"]["noise0"]["failed"] == 1
    assert groups["noise"]["noise1"]["missing"] == 1


def test_daily_hash_clock_and_fit_receipt(tmp_path):
    clock = 48 * np.arange(1, 5)
    path = tmp_path / "daily.npz"
    np.savez(path, obs=np.ones((4, 6)), clock=clock)
    digest = sha(path)
    assert audit.read_daily(path, digest, clock, replay=True).shape == (4, 6)
    with pytest.raises(AssertionError):
        audit.read_daily(path, digest, clock + 1, replay=True)
    with pytest.raises(ValueError):
        audit.read_daily(path, "incorrect", clock, replay=True)
    weights = tmp_path / "weights.npz"
    np.savez(weights, a=np.ones(1))
    fit = dict(step=1, weights=sha(weights), network=dict(width=2))
    write(
        tmp_path / "run.json",
        dict(completed=1, network=fit["network"], checkpoints={"1": dict(file=weights.name, sha=fit["weights"])}),
    )
    fit["report"] = sha(tmp_path / "run.json")
    assert audit.verify_fit(dict(fit=fit), dict(fit_path=str(tmp_path)), None) == fit
    np.savez(weights, a=np.zeros(1))
    with pytest.raises(ValueError):
        audit.verify_fit(dict(fit=fit), dict(fit_path=str(tmp_path)), None)


def test_test_partition_guard_precedes_scientific_roster_read(tmp_path, monkeypatch):
    candidate = dict(backend="daily", source={}, physics="physics", protocol=audit.assess.protocol())
    contract = dict(
        group="test",
        days=audit.DAYS,
        check_days=audit.CHECK,
        limit=40,
        arms=list(inverse.HOLDOUTS),
        noise=[0.0, 1.0],
        tags=audit.shared_inverse.expected_tags(list(inverse.HOLDOUTS), [0.0, 1.0]),
        root=str(tmp_path),
        panel=str(tmp_path),
        roster=dict(group="test"),
        source={},
        candidate=candidate,
        freeze=None,
    )
    record = dict(
        complete=True,
        contract=contract,
        prior=None,
        channels=inverse.CHANNELS,
        obs=audit.OBS,
        parameter_names=audit.PARAMS,
        bounds=[inverse.LOWER.tolist(), inverse.UPPER.tolist()],
        physics="physics",
    )
    monkeypatch.setattr(audit, "source_matches", lambda record: None)
    monkeypatch.setattr(audit, "scripts", lambda names: {})

    def forbidden(*args):
        raise AssertionError("scientific roster must not be opened")

    monkeypatch.setattr(audit.data, "roster", forbidden)
    write(tmp_path / "run.json", record)
    write(tmp_path / "complete.json", dict(group="test", run=sha(tmp_path / "run.json")))
    with pytest.raises(ValueError, match="test freeze required"):
        audit.contract_for(SimpleNamespace(run=tmp_path, root=None, panel=tmp_path, freeze=None))
