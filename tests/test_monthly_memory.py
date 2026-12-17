"""Small checks independent of the archived field data."""

from dataclasses import dataclass

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining.memory_panel import zero_limit
from research.monthly_coarse_graining.memory_swap import D, F, H, inject, storage, weights
from research.monthly_coarse_graining.rain_timing import only_second
from research.monthly_coarse_graining.zero_days import alternatives


@pytest.fixture(autouse=True)
def delivery_precision():
    with jax.enable_x64():
        yield


@dataclass(frozen=True)
class Example:
    fields_by_component: dict


def make_state(offset):
    w = weights(np.arange(11))
    x = np.zeros((1, 11, 6))
    x[0, :, 3] = np.arange(11) / 100 + 0.1 + np.linspace(0, offset, 11)
    amount = w @ x[0, :, 3]
    fields = dict(mc=x.copy(), mcl=x.copy(), humrel=np.array([offset]))
    return Example(
        {
            H: dict(**fields, water2infilt=np.zeros((1, 6))),
            F: dict(**fields, tot_watsoil_beg=np.array([amount])),
            D: dict(humrel=np.array([offset])),
        }
    )


def test_nodal_quadrature_is_source_expansion():
    dz = np.r_[0.0, 2.0 ** np.arange(10)]
    x = np.linspace(0.3, 0.1, 11) ** 2
    direct = (dz[1:] * (3 * x[1:] + x[:-1]) / 8 + dz[1:] * (3 * x[:-1] + x[1:]) / 8).sum()
    np.testing.assert_allclose(weights(dz) @ x, direct)
    np.testing.assert_equal(weights(dz).sum(), dz.sum())
    with pytest.raises(ValueError):
        weights(np.ones(11))


def test_storage_swap_does_not_change_recipient_or_first_stress():
    a, b = make_state(0.0), make_state(0.05)
    w = weights(np.arange(11))
    prior = storage(a.fields_by_component, w)
    x = inject(a, b, "deep", w).fields_by_component
    assert storage(x, w) > prior
    assert storage(a.fields_by_component, w) == prior
    np.testing.assert_array_equal(x[H]["mc"], x[F]["mc"])
    np.testing.assert_array_equal(x[H]["mc"][:, :9], a.fields_by_component[H]["mc"][:, :9])
    np.testing.assert_array_equal(x[H]["mc"][:, 9:], b.fields_by_component[H]["mc"][:, 9:])
    np.testing.assert_array_equal(x[D]["humrel"], a.fields_by_component[D]["humrel"])
    np.testing.assert_allclose(
        storage(inject(a, b, "profile", w).fields_by_component, w), storage(b.fields_by_component, w)
    )


def test_redistribution_keeps_amount_but_exchanges_contrast():
    a, b = make_state(0.0), make_state(0.05)
    w = weights(np.arange(11))
    x = inject(a, b, "shape", w).fields_by_component
    np.testing.assert_allclose(storage(x, w), storage(a.fields_by_component, w))
    np.testing.assert_allclose(np.diff(x[H]["mc"][0, 9:, 3]), np.diff(b.fields_by_component[H]["mc"][0, 9:, 3]))
    with pytest.raises(ValueError):
        inject(a, b, "none", w)


def test_shift_conserves_contrast_and_requires_no_donor_water():
    w = weights(np.arange(11))
    a = make_state(0.0)
    x = inject(a, a, "shift", w, -0.2).fields_by_component
    np.testing.assert_allclose(storage(x, w), storage(a.fields_by_component, w) - 0.2)
    np.testing.assert_allclose(np.diff(x[H]["mc"][0, 9:, 3]), np.diff(a.fields_by_component[H]["mc"][0, 9:, 3]))
    np.testing.assert_array_equal(x[H]["mc"], x[F]["mcl"])
    with pytest.raises(ValueError):
        inject(a, make_state(0.01), "shift", w, 0.2)
    with pytest.raises(ValueError):
        inject(a, a, "shift", w, -25.0)


def test_single_root_support_does_not_require_exact_unity():
    roots = np.zeros((2, 2, 11))
    roots[0, :, 1] = np.nextafter(1.0, 0.0)
    roots[0, 1, 2] = 1 - roots[0, 1, 1]
    roots[1, 0, 3] = 1
    np.testing.assert_array_equal(only_second(roots), [[True, False], [False, False]])


def test_zero_limit_against_pilot_daily_budget():
    import jax.numpy as jnp

    from research.monthly_coarse_graining.carbon_pilot import day

    stock = np.ones(12)
    stock[7] = 1e-8
    parts = np.zeros(12)
    parts[0] = 0.25
    state = jnp.array(np.r_[stock, 5.0, np.ones(4), np.full(4, 0.25)])
    exact, right = zero_limit(stock[None], parts[None])
    for x, target in ((0.0, exact), (1e-12, right)):
        _, b = day(state, jnp.array(np.r_[x, parts, 0.5]), (0.3, 40.0))
        np.testing.assert_allclose(b.npp, target[0], atol=1e-11, rtol=0)
    assert exact[0] == pytest.approx(0.0) and right[0] == pytest.approx(-0.25)


def test_monthly_controls_never_borrow_from_another_month():
    gpp = np.array([0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 1e-10])
    cases = dict(alternatives(gpp, [2, 3, 2]))
    for k, y in cases.items():
        if not k.startswith("leak"):
            np.testing.assert_allclose(np.add.reduceat(y, [0, 2, 5]), [0, 3, 1e-10])
    np.testing.assert_array_equal(cases["move_to_zero"] > 0, [0, 0, 1, 1, 1, 1, 1])
    for k in ("move_positive", "mean_positive"):
        np.testing.assert_array_equal(cases[k] > 0, gpp > 0)
    np.testing.assert_allclose(cases["move_to_zero"][2], 1e-8)
