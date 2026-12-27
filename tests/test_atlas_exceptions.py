import numpy as np
import pytest

from research.monthly_coarse_graining import atlas_exceptions as ex


def test_distinct_first_events_and_annual_boundary():
    ref = np.zeros((18250, 6))
    alt = ref.copy()
    alt[364, 1] = 1e-7
    alt[365, 0] = -1e-11
    alt[367:, 3] = 3.0
    record = ex.audit.compare(ref, alt)
    x = ex.difference(ref, alt, record)
    assert x["first"]["gpp_sign"] == dict(day=366, year=1962, doy=1)
    assert x["first"]["recorded"]["day"] == 365
    assert x["first"]["stock_gt_001"] == dict(day=368, year=1962, doy=3)
    assert x["daily"][-1]["day"] == 18250
    assert x["daily"][-1]["compact"][3] == 3
    with pytest.raises(ValueError, match="registered alert"):
        ex.difference(ref, ref, record)


def test_refusal_is_not_a_completed_teacher():
    y = np.zeros((18250, 6))
    y[365, 0] = -0.001
    row = dict(year=1962, doy=1, clock=48 * 366, reasons=["negative_gpp"], gpp=-0.003, npp=0.0, after={"leaf": 1})
    r = ex.rejected(y, row)
    assert r["native"][0] == -0.001 and r["refused_gpp"] == -0.003 and r["native_negative_days"] == 1
    with pytest.raises(ValueError, match="refusal clock"):
        ex.rejected(y, dict(row, doy=366))
