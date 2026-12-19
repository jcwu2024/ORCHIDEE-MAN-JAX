"""Independent monthly sampling, continuous carry and sparse physical gradients."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import daily_inverse
from research.monthly_coarse_graining import hybrid_observe as hybrid


def test_monthly_reduction_and_legacy_projection():
    with jax.enable_x64():
        days = np.arange(1.0, 731.0)
        daily = np.stack((days, 0.5 * days, days * 3.0, -days * 2.0, days / 8, days / 16), axis=1)
        observed = jax.vmap(hybrid.monthly)(jnp.asarray(daily.reshape(2, 365, 6)))
        assert observed.shape == (2, 12, 7)
        np.testing.assert_array_equal(observed[0, 0], [16.0, 8.0, 93.0, -62.0, 2.0, 1.0, 3.0])
        np.testing.assert_array_equal(observed[0, 1, 2:4], [177.0, -118.0])
        np.testing.assert_array_equal(observed[1, -1, 2:4], [2190.0, -1460.0])
        np.testing.assert_array_equal(hybrid.legacy_projection(observed), daily_inverse.observe(daily))
        jac = np.broadcast_to(np.asarray(observed)[..., None], (*observed.shape, 4))
        expected = np.broadcast_to(np.asarray(daily_inverse.observe(daily))[:, None], (52, 4))
        np.testing.assert_array_equal(hybrid.legacy_projection(jac), expected)
        with pytest.raises(ValueError, match="no-leap year"):
            hybrid.monthly(jnp.zeros((366, 6)))


class ToyState(NamedTuple):
    stock: object
    clock: object


class ToyDays(NamedTuple):
    drivers: object
    new_year: object
    end_clock: object


class ToyDaily(NamedTuple):
    obs: object


def toy_module():
    def begin(p, column):
        return column

    def encode(p, norm, days):
        return days._replace(drivers=days.drivers * norm + p)

    def scan(site, initial, params, days, p, norm, *, remat=False):
        assert remat

        def advance(state, day):
            driver, opening, clock = day
            checkify.check(state.clock + 48 == clock, "toy source clock")
            gain = jnp.dot(params, driver) + jnp.where(opening, site, 0.0)
            value = state.stock + gain
            rec = ToyDaily(jnp.stack((gain, gain - 1.5, value, -2.0 * value, 0.5 * gain, gain)))
            return ToyState(value, clock), rec

        return jax.lax.scan(jax.checkpoint(advance), initial, days)

    return SimpleNamespace(begin=begin, encode=encode, scan=scan)


def test_reusable_checked_jvp_and_complete_sparse_reverse():
    with jax.enable_x64():
        module = toy_module()
        n = 3 * 365
        driver = np.broadcast_to(np.arange(1.0, 5.0), (n, 4)).copy()
        days = ToyDays(driver, np.arange(n) % 365 == 0, np.arange(1, n + 1) * 48)
        params = np.array([2.0, 3.0, 0.3, 4.0])
        initial = ToyState(np.asarray(10.0), np.asarray(0))
        observer, timing = hybrid.prepare(
            module, np.asarray(0.5), initial, params, days, np.asarray(0.0), np.asarray(1.0), [1963, 1964, 1965]
        )
        assert len(timing["calls"]) == 3
        scale = np.array([1.1, 0.8, 1.1, 0.9])
        result, first = observer.evaluate(scale)
        gain = np.dot(params * scale, driver[0])
        np.testing.assert_allclose(result.estimate[-1, -1, 2], 10.0 + n * gain + 1.5)
        np.testing.assert_allclose(result.jacobian_multiplier[-1, -1, 2], n * params * driver[0])
        np.testing.assert_allclose(result.jacobian_physical[-1, -1, 2], n * driver[0])
        np.testing.assert_allclose(result.jacobian_multiplier[0, 0, 0], params * driver[0])
        np.testing.assert_allclose(result.estimate[:, :, 6], result.estimate[:, :, 4] + result.estimate[:, :, 5])
        assert "compile" in first["build"]
        pure = jax.jit(checkify.checkify(observer.observe))
        error, estimate = pure(jnp.asarray(scale))
        error.throw()
        np.testing.assert_array_equal(estimate, result.estimate)
        rerun, second = observer.evaluate(scale * 0.9)
        assert second["build"] == {"reused": True} and not np.array_equal(rerun.estimate, result.estimate)

        # Missing 1964 and mixed channels, with two independent repetitions of a date.
        index = np.array([0, (2 * 12 + 11) * 7 + 2, (2 * 12 + 11) * 7 + 2], dtype=np.int32)
        expected = result.estimate.reshape(-1)[index]
        sparse = hybrid.Sparse(index, expected - [0.25, -0.125, 0.5], np.array([0.5, 2.0, 1.0]))
        loss, loss_time = observer.loss_gradient(scale, sparse, result)
        residual = (expected - sparse.value) / sparse.sigma
        np.testing.assert_allclose(loss.value, 0.5 * np.dot(residual, residual))
        np.testing.assert_allclose(loss.gradient_multiplier, loss.contraction)
        np.testing.assert_allclose(loss.gradient_physical, loss.gradient_multiplier / params)
        again, loss_reused = observer.loss_gradient(scale, sparse, result)
        np.testing.assert_array_equal(again.gradient_multiplier, loss.gradient_multiplier)
        assert loss_reused["build"] == {"reused": True} and "compile" in loss_time["build"]
        with pytest.raises(ValueError, match="multipliers"):
            observer.evaluate([1.0, 1.0, 3.0, 1.0])
        with pytest.raises(ValueError, match="sigma"):
            observer.loss_gradient(scale, sparse._replace(sigma=np.zeros(3)), result)


def test_source_clock_failure_stays_checked():
    with jax.enable_x64():
        module = toy_module()
        clock = 48 * np.arange(1, 366)
        clock[17] += 1
        weather = ToyDays(np.ones((365, 4)), np.arange(365) == 0, clock)
        observer, _ = hybrid.prepare(
            module,
            np.asarray(0.0),
            ToyState(np.asarray(0.0), np.asarray(0)),
            np.array([2.0, 3.0, 0.3, 4.0]),
            weather,
            np.asarray(0.0),
            np.asarray(1.0),
            [1963],
        )
        with pytest.raises(checkify.JaxRuntimeError, match="toy source clock"):
            observer.evaluate(np.ones(4))


def test_sparse_csv_date_channel_sigma_and_order(tmp_path):
    path = tmp_path / "observations.csv"
    header = "year,month,variable,value,sigma\n"
    path.write_text(header + "1965,12,AGB,3.0,0.2\n1963,2,Ra,4,0.5\n1965,12,AGB,3.1,0.3\n")
    years = [1963, 1964, 1965]
    sparse, digest = hybrid.read_observations(path, years)
    assert len(digest) == 64
    np.testing.assert_array_equal(sparse.index, [(2 * 12 + 11) * 7 + 2, 7 + 6, (2 * 12 + 11) * 7 + 2])
    np.testing.assert_array_equal(sparse.value, [3.0, 4.0, 3.1])
    np.testing.assert_array_equal(sparse.sigma, [0.2, 0.5, 0.3])
    for data in ("1965,12,AGB,3,0", "1965,12,AGB,3,-0.1", "1965,12,AGB,3,nan", "1965,12,AGB,inf,1"):
        path.write_text(header + data + "\n")
        with pytest.raises(ValueError, match="value or sigma"):
            hybrid.read_observations(path, years)
    for data in ("1962,1,AGB,3,1", "1965,13,AGB,3,1"):
        path.write_text(header + data + "\n")
        with pytest.raises(ValueError, match="date outside"):
            hybrid.read_observations(path, years)
    path.write_text(header + "1965,12,UNKNOWN,3,1\n")
    with pytest.raises(ValueError, match="invalid observation row"):
        hybrid.read_observations(path, years)
    path.write_text(header)
    with pytest.raises(ValueError, match="empty observation"):
        hybrid.read_observations(path, years)
