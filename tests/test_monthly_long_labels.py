"""Check 24-year training label prefix and base control comparison contracts."""

import numpy as np
import pytest

from research.monthly_coarse_graining import long_labels as labels


def training_arrays(n):
    return dict(obs=np.ones((n, 6)), gpp=np.ones((n, 2)), humrel=np.ones((n, 2)), active=np.ones((n, 2), bool))


def test_prefix_checks_explicit_gpp_and_humidity_gates():
    prefix = training_arrays(2190)
    extended = training_arrays(labels.DAYS)
    prefix["gpp"][0, 0] = 0.0
    extended["gpp"][0, 0] = 1e-9
    prefix["humrel"][1, 0] = 1e-8
    extended["humrel"][1, 0] = 1e-8 + 1e-9
    result = labels.compare_prefix(prefix, extended)
    assert result["mismatch"] == 0
    assert not result["pass_all"]
    assert result["gates"]["fields"]["gpp_zero"]["mismatch"] == 1
    assert result["gates"]["fields"]["humrel_available"]["mismatch"] == 1
    extended["gpp"][0, 0] = 0.0
    extended["humrel"][1, 0] = 1e-8
    assert labels.compare_prefix(prefix, extended)["pass_all"]


def test_long_base_daily_readout_uses_only_first_24_years():
    reference = dict(obs=np.ones((2 * labels.DAYS, 6)), clock=np.arange(2 * labels.DAYS, dtype=np.int64))
    target = dict(obs=reference["obs"][: labels.DAYS].copy(), clock=reference["clock"][: labels.DAYS].copy())
    reference["obs"][labels.DAYS :, :] = np.nan
    out = labels.compare_control_prefix(reference, target)
    assert out["pass_all"] and out["samples"] == 7 * labels.DAYS
    assert out["zero_gpp"]["samples"] == labels.DAYS
    target["clock"][100] = -1
    assert not labels.compare_control_prefix(reference, target)["pass_all"]


def test_original_schema_and_fixed_training_arm_scope():
    assert labels.DAYS == 8760 and labels.YEARS == 24
    assert labels.SITES == ("021.0-111.0", "189.0-093.0", "313.0-079.0")
    assert labels.ARMS == ("base", "vc90", "vc110", "slow_minus", "slow_plus")
    prefix, extended = training_arrays(2190), training_arrays(labels.DAYS)
    del extended["active"]
    with pytest.raises(ValueError, match="field set"):
        labels.compare_prefix(prefix, extended)
