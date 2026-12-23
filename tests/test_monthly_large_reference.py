"""Reject changed D1 starts and weather before scoring a mixed response."""

from typing import NamedTuple

import numpy as np
import pytest

from research.monthly_coarse_graining import large_reference as ref


class Days(NamedTuple):
    end_clock: object
    new_year: object
    air: object


def test_changed_initialization_or_forcing_cannot_be_used_as_a_parameter_probe():
    n = ref.PROBE_DAYS
    days = Days(48 * np.arange(1, n + 2), np.arange(n + 1) % 365 == 0, np.arange(n + 1, dtype=float))
    a = dict(site=np.zeros(1), column=np.zeros(2), params=np.array([1.0, 2.0, 3.0, 4.0]), seed=np.array([1.0, 2.0]))
    case = ref.Case(**a, days=days)
    result = ref.check_origin(case, a, days)
    assert result["weather_days"] == 2190 and result["initial_fields"] == 4
    different = days.air.copy()
    different[-1] += 1
    ref.check_origin(case, a, days._replace(air=different))
    different[n - 1] += 1
    with pytest.raises(AssertionError):
        ref.check_origin(case, a, days._replace(air=different))
    with pytest.raises(AssertionError):
        ref.check_origin(case, {**a, "seed": a["seed"] + 1}, days)
    for arm in ref.ARMS:
        changed = ref.intervention(case, arm)
        np.testing.assert_array_equal(changed.params, case.params * ref.daily_labels.ARMS[arm])
        assert changed.column is case.column and changed.days.end_clock[-1] == 48 * n
    with pytest.raises(ValueError):
        ref.intervention(case, "vc90")


def test_reject_outside_admitted_scope_before_io(tmp_path):
    with pytest.raises(ValueError):
        ref.physical(tmp_path, "unknown", {})
    with pytest.raises(ValueError):
        ref.probes(tmp_path, "unknown", None, None)
