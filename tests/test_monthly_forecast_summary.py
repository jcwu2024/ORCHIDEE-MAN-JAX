import pytest

from research.monthly_coarse_graining import forecast_summary as summary


def sample(site, target, selected, amount):
    return dict(
        family="m96",
        cohort="weak",
        group="resp",
        site=site,
        prediction="linear",
        residual="shared",
        target=target,
        selected=selected,
        fit_delta=amount,
        future_delta=amount,
    )


def test_separate_truths_keep_ties_and_no_change():
    rows = [
        sample("s", "base", "resp_minus", 2.0),
        sample("s", "resp_minus", "tie", None),
        sample("s", "resp_plus", "base", 0.0),
        sample("r", "resp_minus", "resp_minus", -2.0),
        sample("r", "resp_plus", "resp_minus", 1.0),
    ]
    base, changed = summary.decisions(rows)
    assert base["truth"] == "base" and base["wrong_move"] == base["future_worse"] == 1
    assert base["complete_sites"] == 1 and base["reference_sites"] == 7
    assert changed["complete_sites"] == 2 and changed["n"] == 4
    assert changed["correct"] == changed["wrong_move"] == changed["ties"] == changed["stayed"] == 1
    assert changed["future_better"] == changed["future_worse"] == changed["future_same"] == 1
    with pytest.raises(ValueError):
        list(summary.decisions(rows[:-1]))
    with pytest.raises(ValueError):
        list(summary.decisions(rows + rows))


def test_both_signs_and_missing_difference():
    steps = summary.shared_gradient.STEPS
    trials = [
        dict(
            step=h,
            axis=axis,
            sign=sign,
            events={**{k: dict(days=1) for k in summary.probe.MASKS}, "observed_fixed": False},
        )
        for h in steps
        for axis in summary.PARAMS
        for sign in (-1, 1)
    ]
    failures = [[0] * 4 for _ in steps]
    failures[0][0] = None
    checks = list(
        summary.differences(dict(agreement=dict(fd_misses=failures, fd_max_scaled=failures), branch_changes=trials[1:]))
    )
    assert len(checks) == 12 and checks[0]["successful"] == 1 and checks[0]["failures"] is None
    assert checks[1]["supply"] == checks[1]["changed_sides"] == 2


def test_timing_medians_leave_warmup_and_compile_separate():
    builds = {
        key: dict(reused=key != "weather", lower=dict(cpu_s=2.0), compile=dict(cpu_s=4.0)) for key in summary.PHASES
    }
    timings = {
        key: dict(warm=dict(cpu_s=7.0), measurements=[dict(cpu_s=t, wall_s=t + 1) for t in (3.0, 1.0, 2.0)])
        for key in builds
    }
    record = dict(builds=builds, timings=timings)
    rows = list(summary.costs(record))
    assert rows[0]["compile_cpu_s"] == 6 and rows[1]["compile_cpu_s"] == 0
    assert all(r["cpu_s"] == 2.0 and r["wall_s"] == 3.0 and r["warm_cpu_s"] == 7.0 for r in rows)
    timings["jvp"]["measurements"].pop()
    with pytest.raises(ValueError):
        list(summary.costs(record))
