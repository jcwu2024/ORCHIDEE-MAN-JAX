"""Small synthetic timing checks; no external data or model weights."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import psutil
import pytest
import test_monthly_large_model as model_cases

from research.monthly_coarse_graining import large_boundary, large_speed
from research.monthly_coarse_graining.bridge_origin_data import Case

template = model_cases.template


def test_fixed_observation_projection():
    c = large_speed.projection(50)
    scales = np.repeat(large_speed.SCALES, [12, 12, 1, 1])
    assert c.shape == (1300,) and np.all(c > 0)
    per_year = (c.reshape(50, 26) * scales).sum(axis=1)
    np.testing.assert_allclose(per_year, np.full(50, 1 / 50), atol=1e-14)
    np.testing.assert_allclose((c.reshape(50, 26) * scales).sum(), 1.0)


def test_timing_records_signed_success_even_if_strict_rejects(template):
    process = psutil.Process()
    original = process.cpu_affinity()
    # This fixture only restricts the test process, restoring the caller's
    # affinity afterwards. The actual production caller pins the process.
    process.cpu_affinity([original[0]])
    try:
        with jax.enable_x64():
            norm, site, column, params, seed, days = model_cases.inputs(template, n=730)
            # Strong enough reserves to admit one source-signed, weak-light day.
            seed = seed.at[7].set(40.0)
            days = days._replace(air=days.air._replace(swdown=days.air.swdown.at[1].set(0.001)))
            case = Case(site, column, params, seed, days)
            p = large_boundary.initialize("lstm")
            result = large_speed.measure(case, p, norm, repeats=1)
            json.dumps(result, allow_nan=False)
            assert result["status"] == "ok", result["signed"]
            assert result["projection_length"] == 52 and result["years"] == 2
            signed, strict = result["signed"], result["strict"]
            assert signed["status"] == "ok" and strict["status"] == "failed"
            assert "unsupported plant transition" in strict["forward"]["error"]
            assert strict["forward"]["warmup"]["diagnostics"]["first_invalid_carbon_clock"] == 96
            daily = signed["forward"]["warmup"]["diagnostics"]
            assert daily["last_clock"] == 730 * 48
            assert daily["negative_days"] >= 1 and daily["carbon_valid_prefix_days"] == 730
            assert max(daily["closure"].values()) < 1e-8
            for row in (signed["forward"], signed["reverse"], signed["jvp"]):
                assert row["median_s"] > 0 and row["build"]["temp_bytes"] >= 0
                assert row["warmup"]["status"] == "ok" and row["calls"][0]["repeated_equal"]
            d = signed["duality"]
            assert d["passed"] and np.all(np.isfinite(d["physical_gradient"]))
            np.testing.assert_allclose(d["reverse_dot"], d["tangent"], atol=d["limit"], rtol=0)
    finally:
        process.cpu_affinity(original)


def test_bad_inputs_rejected_before_timing(template):
    with jax.enable_x64():
        norm, site, column, params, seed, days = model_cases.inputs(template, n=365)
        p = large_boundary.initialize("m48")
        case = Case(site, column, params, seed, days)
        with pytest.raises(ValueError, match="cold clock zero"):
            large_speed.measure(case._replace(column=column._replace(clock=jnp.array(48))), p, norm)
        with pytest.raises(AssertionError):
            wrong = days._replace(end_clock=days.end_clock.at[3].add(1))
            large_speed.measure(case._replace(days=wrong), p, norm)
