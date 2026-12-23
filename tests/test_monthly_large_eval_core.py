"""Synthetic cached cold-source forecasts and yearly process scoring."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_monthly_large_model as model_cases
from jax.experimental import checkify

from research.monthly_coarse_graining import large_boundary, large_eval_core, large_loss
from research.monthly_coarse_graining.bridge_origin_data import Case
from research.monthly_coarse_graining.daily_boundary import Fields

template = model_cases.template


def test_cached_forecast_remains_autonomous_and_uses_each_call_parameters(template):
    with jax.enable_x64():
        norm, site, column, params, seed, days = model_cases.inputs(template, n=730)
        seed = seed.at[7].set(40.0)
        days = days._replace(air=days.air._replace(swdown=days.air.swdown.at[1].set(0.001)))
        case = Case(site, column, params, seed, days)
        p = large_boundary.initialize("lstm")
        runner = large_eval_core.Runner(p, norm)
        record, obs, boundary = runner.forecast(case, signed=True)
        json.dumps(record, allow_nan=False)
        assert record["status"] == "ok", record
        assert not record["build_reused"] and record["temp_bytes"] >= 0 and record["build"]["compile"]["wall_s"] > 0
        assert record["first_day_clock"] == 48 and record["last_clock"] == 730 * 48
        assert record["negative_days"] >= 1 and max(record["closure"].values()) < 1e-8
        assert record["carbon_valid_prefix_days"] == 730
        assert isinstance(obs, np.ndarray) and obs.shape == (730, 6)
        assert isinstance(boundary, Fields)
        assert all(isinstance(x, np.ndarray) for x in boundary)

        # Independently evaluate the same cold trajectory as one uninterrupted
        # scan. The annual inner scan must preserve every carry and emission.
        err, (_, (d, pred)) = jax.jit(checkify.checkify(large_loss.unroll))(p, norm, site, column, params, seed, days)
        err.throw()
        np.testing.assert_allclose(obs, d.obs, atol=1e-8, rtol=0)
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=0, atol=1e-8), boundary, pred.end)

        # The compiled executable must accept dynamic changed eco parameters
        # and physical site properties; it cannot capture the first case.
        changed = case._replace(params=params.at[0].set(72.0), site=site._replace(salt=jnp.asarray(0.6)))
        next_record, next_obs, next_boundary = runner.forecast(changed, signed=True)
        assert next_record["status"] == "ok", next_record
        assert next_record["build_reused"] and next_record["build"] is None
        assert next_record["temp_bytes"] == record["temp_bytes"]
        assert next_record["parameters"][0] == 72.0
        assert np.max(np.abs(next_obs - obs)) > 1e-4
        assert np.max(np.abs(next_boundary.qsurf - boundary.qsurf)) > 1e-8

        # Strict has its own executable and does not inherit signed state.
        failure, bad_obs, bad_boundary = runner.forecast(case, signed=False)
        assert failure["status"] == "failed" and bad_obs is None and bad_boundary is None
        assert "unsupported plant transition" in failure["error"]
        assert failure["first_failure_clock"] == 96 and failure["negative_days"] is None
        assert failure["last_clock"] is None and not failure["build_reused"]
        json.dumps(failure, allow_nan=False)
        second_failure, _, _ = runner.forecast(case, signed=False)
        assert second_failure["build_reused"] and second_failure["first_failure_clock"] == 96

        invalid = case._replace(days=days._replace(end_clock=days.end_clock.at[3].add(1)))
        failed, no_obs, no_boundary = runner.forecast(invalid, signed=True)
        assert failed["status"] == "failed" and no_obs is None and no_boundary is None
        assert failed["first_failure_clock"] == 192 and failed["build"] is None
        json.dumps(failed, allow_nan=False)


def test_annual_stocks_and_fluxes_have_distinct_reductions():
    obs = np.tile(np.arange(1.0, 7.0), (730, 1))
    obs[364, 2:4] = [30.0, 40.0]
    obs[729, 2:4] = [60.0, 80.0]
    obs[365:, [0, 1, 4, 5]] *= 2.0
    result = large_eval_core.annual(obs)
    expected = np.array([[30.0, 40.0, 365.0, 730.0, 1825.0, 2190.0], [60.0, 80.0, 730.0, 1460.0, 3650.0, 4380.0]])
    np.testing.assert_array_equal(result, expected)
    with pytest.raises(ValueError, match="complete no-leap years"):
        large_eval_core.annual(obs[:-1])


def test_process_error_uses_day_end_targets_and_equal_layer_mean():
    n = 730
    base = np.arange(n * 48, dtype=np.float64).reshape(n, 48)
    # Nonconsecutive next cells make the final row of each day distinguishable
    # from borrowing the following day's entry.
    z = dict(
        clock=48 * np.arange(1, n + 1),
        humrel=base,
        next_humrel=base[:, -1] + 11.0,
        qsurf=-base,
        next_qsurf=-base[:, -1] - 17.0,
        shumdiag=np.broadcast_to(np.arange(11.0), (n, 48, 11)),
        stempdiag=np.broadcast_to(np.arange(11.0) + 295.0, (n, 48, 11)),
    )

    def ends(name):
        return np.concatenate((z[name][:, 1:], z["next_" + name][:, None]), axis=1)

    yr = (np.arange(n) // 365 + 1).astype(np.float64)
    predicted = Fields(
        ends("humrel") + yr[:, None],
        ends("qsurf") - 2 * yr[:, None],
        np.zeros((n, 48)),  # growth is continuous forecast output, but not part of these four MAEs
        z["stempdiag"] + yr[:, None, None] * np.arange(11.0),
        z["shumdiag"] - 0.5 * yr[:, None, None] * np.arange(11.0),
    )
    # Mean of the layer-wise offsets is 5 for temperature and 2.5 for wetness.
    np.testing.assert_array_equal(
        large_eval_core.process_errors(predicted, z), [[1.0, 2.0, 2.5, 5.0], [2.0, 4.0, 5.0, 10.0]]
    )
    bad = dict(z, next_humrel=z["next_humrel"][:-1])
    with pytest.raises(ValueError, match="following-step"):
        large_eval_core.process_errors(predicted, bad)
    bad = dict(z, clock=z["clock"].copy())
    bad["clock"][1] += 48
    with pytest.raises(AssertionError):
        large_eval_core.process_errors(predicted, bad)
