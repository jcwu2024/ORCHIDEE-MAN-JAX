"""Time charges use complete allocation rows once, even after a failed worker."""

import pytest

from research.monthly_coarse_graining import atlas_consumption as c

JOBS = (17731122, 17731256, 99999999)
LINE = "17731256_2|FAILED|1:0|784|1|n|||2026-12-27T12:16:02|2026-12-27T12:16:12|2026-12-27T12:29:16|784"


def test_step_not_double_billed():
    raw = c.rows("\n".join(LINE.replace("_2", "_2" + k) for k in ("", ".0", ".batch", ".extern")), JOBS)
    assert len(raw) == 1 and raw[0]["wait_s"] == 10
    summary = c.costs(raw, final=False)
    assert summary["seconds"] == 784 and summary["tariff_estimate_cny"] == pytest.approx(784 * 0.05 / 3600)
    assert summary["worst_including_unreported_cny"] < 12
    with pytest.raises(ValueError, match="repeated"):
        c.costs(raw + raw, final=False)
    with pytest.raises(ValueError, match="gaps"):
        c.costs(raw, final=True)


def test_fail_closed():
    for alt in ("17731256_4", "99999999_1", "99999999_40"):
        with pytest.raises(ValueError, match="unauthorized"):
            c.rows(LINE.replace("17731256_2", alt), JOBS)
    with pytest.raises(ValueError, match="allocation"):
        c.rows(LINE.replace("FAILED", "RUNNING"), JOBS)
    with pytest.raises(ValueError, match="allocation"):
        c.rows(LINE.replace("784|1|", "784|2|"), JOBS)


def test_full_maximum():
    rr = []
    for i in range(40):
        job = JOBS[0 if i == 0 else 1 if i < 4 else 2]
        rr.extend(
            c.rows(
                LINE.replace("17731256_2", str(job) + "_" + str(i))
                .replace("784", "21600")
                .replace("12:29:16", "18:16:12"),
                JOBS,
            )
        )
    summary = c.costs(rr, final=True)
    assert summary["allocated_core_hours"] == 240 and summary["tariff_estimate_cny"] == 12 and not summary["over_limit"]
