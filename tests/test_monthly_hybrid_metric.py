"""Synthetic first-round receipt, strict axes and weighted MAP arithmetic."""

import csv

import numpy as np
import pytest
from scipy.linalg import solve_triangular

from research.monthly_coarse_graining import daily_bundle, error_metric, hybrid_metric, hybrid_observe
from research.monthly_coarse_graining.delivery_capture import sha

PHYSICS = "a" * 40


def write(path, value):
    path.write_bytes(daily_bundle.json_bytes(value))


def synthetic_factor(monkeypatch):
    rng = np.random.default_rng(485)
    residual = rng.normal(0.0, 0.1, size=(2, len(error_metric.fit.FIT_ARMS), 78))
    cov, lower = error_metric.moment(residual)
    monkeypatch.setattr(hybrid_metric, "FACTOR_ARRAY_SHA", sha(lower.astype("<f8").tobytes(order="C")))
    return residual, cov, lower


def synthetic_sources(tmp_path, monkeypatch):
    residual, cov, lower = synthetic_factor(monkeypatch)
    monkeypatch.setattr(hybrid_metric, "FIT_REPORT_SHA", "b" * 64)
    monkeypatch.setattr(hybrid_metric, "WEIGHT_SHA", "c" * 64)
    monkeypatch.setattr(hybrid_metric, "TRAINING_REPORT_SHA", "d" * 64)
    fit = dict(report="b" * 64, weights="c" * 64, step=730, network={"seed": 17, "width": 24, "memory": 48})
    backend, _, _, _ = daily_bundle.backend_spec("rooted")
    candidate = hybrid_metric.assess.fingerprint("rooted", fit, PHYSICS, hybrid_metric.scripts(backend.sources))
    freeze = tmp_path / "frozen.json"
    plan = dict(
        selection=hybrid_metric.shared_data.SELECTION,
        protocol=hybrid_metric.assess.protocol(),
        names=[hybrid_metric.WINNER],
        authorized=[candidate],
        decision={"winner": hybrid_metric.WINNER},
        validation={hybrid_metric.WINNER: {"candidate": candidate, "sha": "e" * 64, "folder": "private/validation"}},
        script=hybrid_metric.scripts(("shared_selection",)),
    )
    write(freeze, plan)
    monkeypatch.setattr(hybrid_metric, "FREEZE_SHA", sha(freeze.read_bytes()))
    metric = tmp_path / "original"
    metric.mkdir()
    error_metric.package.save_npz(metric / "error.npz", dict(residuals=residual, covariance=cov, factor=lower))
    archive = sha((metric / "error.npz").read_bytes())
    monkeypatch.setattr(hybrid_metric, "METRIC_ARCHIVE_SHA", archive)
    record = dict(
        source=hybrid_metric.scripts(error_metric.SOURCES),
        candidate=candidate,
        freeze=hybrid_metric.FREEZE_SHA,
        selection=hybrid_metric.shared_data.SELECTION,
        arms=list(error_metric.fit.FIT_ARMS),
        prior=error_metric.PRIOR.tolist(),
        sites=["synthetic-1", "synthetic-2"],
        archive=archive,
        winner=hybrid_metric.WINNER,
        training=hybrid_metric.TRAINING_REPORT_SHA,
        command=["private/training"],
    )
    write(metric / "run.json", record)
    monkeypatch.setattr(hybrid_metric, "METRIC_REPORT_SHA", sha((metric / "run.json").read_bytes()))
    write(metric / "complete.json", dict(run=hybrid_metric.METRIC_REPORT_SHA, group="train"))
    return freeze, metric, candidate, lower


def test_pack_load_and_pinned_numeric_tampering(tmp_path, monkeypatch):
    freeze, metric, candidate, lower = synthetic_sources(tmp_path, monkeypatch)
    folder = tmp_path / "portable"
    manifest, digest = hybrid_metric.pack(freeze, metric, folder)
    assert {p.name for p in folder.iterdir()} == {"factor.npz", "manifest.json"}
    assert digest == sha((folder / "manifest.json").read_bytes())
    with np.load(folder / "factor.npz", allow_pickle=False) as z:
        assert z.files == ["factor"]
        np.testing.assert_array_equal(z["factor"], lower)
    assert b"private/" not in (folder / "manifest.json").read_bytes()
    assert b"residuals" not in (folder / "manifest.json").read_bytes()
    a, check, receipt = hybrid_metric.load_factor(folder, PHYSICS)
    np.testing.assert_array_equal(a, lower)
    assert check == manifest and receipt == digest
    bundle = dict(
        backend="rooted",
        candidate=candidate,
        authorization=manifest["authorization"],
        fit=dict(original=candidate["fit"], derived=dict(candidate["fit"], report="f" * 64)),
    )
    hybrid_metric.match_bundle(bundle, manifest)
    with pytest.raises(ValueError, match="weight receipts"):
        hybrid_metric.match_bundle(
            dict(bundle, fit=dict(bundle["fit"], derived=dict(candidate["fit"], weights="f" * 64))), manifest
        )
    with pytest.raises(ValueError, match="physical tree"):
        hybrid_metric.load_factor(folder, "b" * 40)
    changed = lower.copy()
    changed[0, 0] += 0.01
    (folder / "factor.npz").unlink()
    error_metric.package.save_npz(folder / "factor.npz", dict(factor=changed))
    with pytest.raises(ValueError, match="payload changed"):
        hybrid_metric.load_factor(folder, PHYSICS)
    # Rewriting the self-describing file hash cannot change the pinned array identity.
    write(folder / "manifest.json", dict(manifest, factor=hybrid_metric.factor_receipt(folder / "factor.npz")))
    with pytest.raises(ValueError, match="numerical factor identity"):
        hybrid_metric.load_factor(folder, PHYSICS)


def test_pack_rejects_changed_original_report_or_freeze(tmp_path, monkeypatch):
    freeze, metric, _, _ = synthetic_sources(tmp_path, monkeypatch)
    raw = (metric / "run.json").read_bytes()
    (metric / "run.json").write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="error report identity"):
        hybrid_metric.pack(freeze, metric, tmp_path / "rejected")
    (metric / "run.json").write_bytes(raw)
    freeze.write_bytes(freeze.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="frozen plan"):
        hybrid_metric.pack(freeze, metric, tmp_path / "rejected")


def write_csv(path, axes, *, bad_sigma=False):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("value", "sigma", "variable", "month", "year"))
        for i, (year, month, name) in enumerate(axes):
            writer.writerow((i + 0.5, 0 if bad_sigma and i == 0 else i + 1.0, name, month, year))


def test_csv_is_canonical_and_refuses_nearby_observation_axes(tmp_path):
    path = tmp_path / "observations.csv"
    axes = list(reversed(hybrid_metric.AXES))
    write_csv(path, axes)
    sparse, digest = hybrid_metric.read_observations(path)
    assert digest == sha(path.read_bytes())
    np.testing.assert_array_equal(sparse.index, hybrid_metric.indices())
    np.testing.assert_array_equal(sparse.value, np.arange(78)[::-1] + 0.5)
    np.testing.assert_array_equal(sparse.sigma, np.arange(1, 79)[::-1])
    write_csv(path, axes[:-1])
    with pytest.raises(ValueError, match="missing frozen observation axes"):
        hybrid_metric.read_observations(path)
    write_csv(path, axes[:-1] + axes[:1])
    with pytest.raises(ValueError, match="duplicate observation axis"):
        hybrid_metric.read_observations(path)
    for wrong in ((1966, 1, "GPP"), (1963, 1, "AGB"), (1963, 1, "NPP"), (1963, 13, "Ra")):
        write_csv(path, axes[:-1] + [wrong])
        with pytest.raises(ValueError, match="outside frozen 78 axes"):
            hybrid_metric.read_observations(path)
    write_csv(path, axes, bad_sigma=True)
    with pytest.raises(ValueError, match="value or sigma"):
        hybrid_metric.read_observations(path)


class Linear:
    def __init__(self):
        self.years = np.asarray(hybrid_metric.YEARS)
        self.params = np.array([60.0, 0.03, 0.3, 75.0])
        rng = np.random.default_rng(948)
        self.design = rng.normal(size=(78, 4)) * 3.0
        self.offset = np.full(78, 4.0)
        self.calls = 0

    def evaluate(self, q):
        pred = np.zeros(3 * 12 * 7)
        jac = np.zeros((3 * 12 * 7, 4))
        index = hybrid_metric.indices()
        pred[index] = self.offset + self.design @ q
        jac[index] = self.design
        pred = pred.reshape(3, 12, 7)
        jac = jac.reshape(3, 12, 7, 4)
        build = (
            {"reused": True}
            if self.calls
            else {"lower": {"cpu_s": 0.01, "wall_s": 0.01}, "compile": {"cpu_s": 0.02, "wall_s": 0.02}, "temp_bytes": 0}
        )
        self.calls += 1
        return hybrid_observe.Evaluation(np.asarray(q).copy(), pred, jac, jac / self.params), {
            "build": build,
            "call": {"cpu_s": 0.001, "wall_s": 0.002},
        }


def test_weighted_solver_matches_independent_linear_map(monkeypatch):
    _, _, lower = synthetic_factor(monkeypatch)
    observer = Linear()
    hidden = np.array([1.06, 0.9, 1.05, 0.93])
    values = observer.offset + observer.design @ hidden
    sigma = np.linspace(0.2, 0.9, 78)
    sparse = hybrid_observe.Sparse(hybrid_metric.indices(), values, sigma)
    j = solve_triangular(lower, observer.design / sigma[:, None], lower=True)
    v = solve_triangular(lower, (values - observer.offset) / sigma, lower=True)
    precision = np.diag(1 / error_metric.PRIOR**2)
    expected = np.linalg.solve(j.T @ j + precision, j.T @ v + precision @ np.ones(4))
    report, initial, final, weighted = hybrid_metric.estimate(observer, sparse, lower)
    assert report["success"] and report["initial"]["local_rank"] == report["final"]["local_rank"] == 4
    assert (
        observer.calls == report["solver"]["executions"] <= 40
        and report["timings"]["reused_executions"] == observer.calls - 1
    )
    np.testing.assert_array_equal(initial.scale, np.ones(4))
    np.testing.assert_allclose(final.scale, expected, atol=1e-8, rtol=0)
    np.testing.assert_allclose(weighted["final_residual"], j @ final.scale - v, atol=1e-12)
    np.testing.assert_allclose(weighted["final_jacobian_multiplier"], j)
    np.testing.assert_allclose(weighted["final_jacobian_physical"], j / observer.params)
    assert report["final"]["data_cost"] == pytest.approx(
        0.5 * np.dot(weighted["final_residual"], weighted["final_residual"])
    )
    assert report["final"]["prior_cost"] > 0
    assert report["final"]["cost"] == pytest.approx(report["solver"]["cost"])
    assert report["final"]["gradient_inf"] < 1e-6
    with pytest.raises(AssertionError):
        hybrid_metric.estimate(observer, sparse._replace(index=sparse.index[::-1]), lower)
