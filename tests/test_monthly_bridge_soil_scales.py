import numpy as np

from research.monthly_coarse_graining import bridge_soil_scales as s


def test_lagged_light_before_calendar_cut_and_weighted_cancellation():
    sw = np.zeros((s.e.DAYS, 48))
    # The final emitting step of the early segment is lit by the first
    # half-hour of the late segment. An interval after 1968 is not available.
    sw[1460, 0] = 10
    sw[0, 1:3] = 10
    sw[-1, -1] = 10
    mask = s.e.next_light(sw)
    assert mask[1459, -1] and not mask[-1, -1]
    truth = np.zeros_like(sw)
    pred = np.zeros_like(sw)
    truth[0, :2] = 0.3, -0.3
    pred[0, :2] = 0.1, 0.1
    truth[1459, -1] = 0.6
    rows = s.arm_rows({"site": "test"}, truth, pred, np.zeros_like(truth), np.zeros_like(pred), mask)
    early = {r["window"]: r for r in rows if r["segment"] == "early"}
    assert early["step"]["steps"] == 3 and early["day"]["windows"] == 2
    np.testing.assert_allclose(early["step"]["physical_abs"], 0.4)
    np.testing.assert_allclose(early["day"]["physical_abs"], 0.2)
    np.testing.assert_allclose(early["year"]["physical"], 0.2)
    np.testing.assert_allclose(early["period"]["physical_abs"], 0.2)


def test_equal_station_and_subgroup_counts():
    entries = []
    for site, arms in (("a", s.e.ARMS[1:]), ("b", ("vc90", "vc110"))):
        for i, arm in enumerate(arms):
            physical = 0.2 if site == "a" else 0.8
            error = 0.1 * (i + 1)
            entries.append(
                dict(
                    stage="b8",
                    mode="carry",
                    seed=43,
                    segment="late",
                    window="step",
                    site=site,
                    arm=arm,
                    steps=10 if site == "a" else 20,
                    windows=10 if site == "a" else 20,
                    physical=physical,
                    predicted=physical + error,
                    error=error,
                    physical_abs=physical,
                    predicted_abs=physical + error,
                    error_abs=error,
                )
            )
    _, summary = s.summarize(entries)
    groups = {r["group"]: r for r in summary}
    assert groups["all"]["sites"] == 1 and groups["all"]["arms"] == 4
    assert groups["slow"]["sites"] == 1 and groups["slow"]["worse_zero"] == 1
    assert groups["vcmax"]["sites"] == 2 and groups["vcmax"]["arms"] == 4
    assert groups["vcmax"]["steps"] == 60 and groups["vcmax"]["better_zero"] == 2
    np.testing.assert_allclose(groups["vcmax"]["physical_abs"], 0.5)
    np.testing.assert_allclose(groups["all"]["error_abs"], 0.25)
