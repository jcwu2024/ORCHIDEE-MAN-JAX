from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import forecast_probe as probe


def test_timing_splits_warmup_and_reuse():
    class Example:
        calls = 0

        def build(self, key, fn, *args):
            return fn, dict(reused=False)

        def call(self, fn, *args):
            self.calls += 1
            return fn(*args), dict(cpu_s=float(self.calls))

    cache = Example()
    record = dict(builds={}, timings={})
    assert probe.measure(cache, record, "jvp", lambda x: x + 1, 3) == 4
    assert cache.calls == 4
    assert record["timings"]["jvp"] == dict(warm=dict(cpu_s=1), measurements=[dict(cpu_s=i) for i in (2, 3, 4)])


def test_central_derivative_and_unavailable_columns():
    h = 1e-4
    v = np.arange(78, dtype=float)
    np.testing.assert_allclose(probe.central([1 - v * h, 1 + v * h], h), v, atol=1e-11)
    assert np.isnan(probe.central([None, v], h)).all()
    with pytest.raises(ValueError):
        probe.central([v, v], 0.2)


def test_branch_masks_round_trip_non_byte_lengths_and_events():
    rng = np.random.default_rng(17)
    a = {k: rng.random((7, i + 1)) > 0.4 for i, k in enumerate(probe.MASKS)}
    shapes = {k: list(v.shape) for k, v in a.items()}
    bits = probe.masks("base", SimpleNamespace(**a))
    other = probe.restored_probe(bits, shapes, "base")
    assert probe.shared_gradient.events(SimpleNamespace(**a), other)["observed_fixed"]
    bits["base.zero"][0] ^= 128
    other = probe.restored_probe(bits, shapes, "base")
    assert probe.shared_gradient.events(SimpleNamespace(**a), other)["zero"]["changes"] == 1
    bits["base.zero"] = bits["base.zero"][:-1]
    with pytest.raises(ValueError):
        probe.restored_probe(bits, shapes, "base")


def test_synthetic_finite_difference_ledger(tmp_path):
    from research.monthly_coarse_graining import compact_package as package

    jac = np.eye(78, 4)
    sigma = np.ones(78)
    weights = np.linspace(0.5, 1.5, 78) / (78 * sigma)
    observation = np.zeros(78)
    masks = {k: np.zeros((1095,), bool) for k in probe.MASKS}
    baseline = SimpleNamespace(**masks)
    arrays = probe.masks("base", baseline)
    changes = []
    samples = []
    for step in probe.shared_gradient.STEPS:
        columns = []
        for j, axis in enumerate(probe.PARAMS):
            endpoints = []
            for sign in (-1, 1):
                prefix = f"{step}.{j}.{sign}"
                values = observation + sign * step * jac[:, j]
                arrays[prefix + ".observations"] = values
                arrays.update(probe.masks(prefix, baseline))
                changes.append(
                    dict(step=step, axis=axis, sign=sign, events=probe.shared_gradient.events(baseline, baseline))
                )
                endpoints.append(values)
            columns.append(probe.central(endpoints, step))
        samples.append(np.stack(columns, axis=1))
    grad = jac.T @ weights
    arrays.update(jacobian=jac, gradient=grad, sigma=sigma, weights=weights, observations=observation)
    record = dict(
        mask_shapes={k: [1095] for k in probe.MASKS},
        branch_changes=changes,
        fd_failures=[],
        agreement=probe.shared_gradient.agreement(jac, grad, np.asarray(samples), sigma, weights),
        daily=package.save_npz(tmp_path / "daily.npz", dict(obs=np.zeros((1095, 6)))),
        arrays=package.save_npz(tmp_path / "derivatives.npz", arrays),
    )
    _, checked, _ = probe.readback(tmp_path, record)
    np.testing.assert_array_equal(checked, jac)
    changes.pop()
    with pytest.raises(ValueError, match="incomplete"):
        probe.readback(tmp_path, record)
