"""Execution costs must be those of the same successful runs used in the science tables."""

import pytest

from research.monthly_coarse_graining import growth_speed


def test_match_against_registration_and_configuration():
    q = [2, 3, 4, 5]
    times = dict(wall_s=4.7, cpu_s=4.0)
    call = dict(
        parameters=q, signed=False, initial_clock=0, first_day_clock=48, last_clock=876000,
        days=18250, status="ok", call=times,
    )
    entry = dict(calls=dict(full=call), outcome={})
    row = dict(site="s", spec={}, params=q, ARJV=2.0, modes=dict(strict=entry))
    reg = dict(status="ok", hot_call_s="4.7")

    def read(arjv=2.0):
        return growth_speed.matched_call(row, "s", {}, q, arjv, "strict", reg)

    assert read() == times
    with pytest.raises(ValueError, match="parameters"):
        read(2.1)
    reg["hot_call_s"] = "4.5"
    with pytest.raises(ValueError, match="duration"):
        read()
    call["status"] = "failed"
    entry["outcome"] = None
    with pytest.raises(ValueError, match="status"):
        read()
    reg.update(status="failed", hot_call_s="")
    assert read() is None
