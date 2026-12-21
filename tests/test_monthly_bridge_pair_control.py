from copy import deepcopy

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_pair_control as control
from research.monthly_coarse_graining import bridge_pair_fit as fit


def test_numpy_reference_cotangent_uses_calendar_and_unequal_denominators():
    rng = np.random.default_rng(616)
    x = rng.normal(size=(5, 730, 6))
    y = rng.normal(size=x.shape)
    y[0, :, 4] = 0
    y[0, :, 3] = 5
    got = control.numpy_terms(x, y)

    def objective(z):
        return 1.25 * sum(fit.obj.pair(x[i], y[i], z, y[0], False)[0] for i in range(1, 5))

    expected = jax.grad(objective)(x[0])
    np.testing.assert_allclose(got["adj"], expected, rtol=1e-11, atol=1e-13)
    assert np.all(got["adj"][:364, 2:4] == 0)
    assert got["scales"][4] == 0.1 and got["scales"][3] == 5


def test_cross_arm_values_and_tolerance():
    a = tuple(np.arange(10) for _ in range(5))
    for k in range(5):
        b = deepcopy(a)
        b[k][0] = 1
        if k in (2, 4):
            fit.verify_shared(a, b)
        else:
            with pytest.raises(ValueError):
                fit.verify_shared(a, b)
    assert control.gap([1.0, 0.0], [1.0, 1e-10]) < 1e-8
    with pytest.raises(ValueError):
        control.gap(1.0, float("nan"))
    with pytest.raises(ValueError):
        control.gap(0.0, 1e-7)
    with pytest.raises(AssertionError):
        control.gap(np.array([True]), np.array([False]))


def test_history_rejects_missing_arms_or_tampered_metrics():
    examples = []
    for i, arm in enumerate(fit.obj.ARMS):
        r = i / 10
        examples.append(
            dict(
                key=["s", arm],
                years=6,
                stats=[0.0] * 9,
                parts=[0.0] * 15,
                loss=0.0,
                term=np.sqrt(r * r + 0.0001) - 0.01,
                trajectory=[r] * 6,
                error=[r] * 6,
            )
        )
    task = (1, [("s", a) for a in fit.obj.ARMS])
    contract = dict(years=dict(s=6), objective="joint", coefficients=[1, 1])
    row = dict(
        examples=examples,
        epoch=1,
        step=1,
        base_repeat=0.0,
        cpu_s=1.0,
        wall_s=1.0,
        norm=2.0,
        update=0.1,
        cotangent_norm=0.01,
        scales=[1.0] * 6,
        **fit.obj.metrics(examples, "joint"),
    )
    fit.check_row(row, 1, task, contract)
    for kw in (
        dict(examples=examples[1:]),
        dict(base_repeat=0.01),
        dict(loss=1.0),
        dict(step=3),
        dict(scales=[0.0] * 6),
        dict(D=0.0),
    ):
        with pytest.raises(ValueError):
            fit.check_row(dict(row, **kw), 1, task, contract)
    assert fit.keep(0) and fit.keep(58) and fit.keep(232) and not fit.keep(231)
