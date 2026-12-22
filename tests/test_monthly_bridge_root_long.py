"""B21b segmented chronology, optical gates and long-control evidence."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_root_long as trial


def test_reference_gate_and_conductance_are_distinct():
    old = {"humrel": np.array([1.0e-8]), "obs": np.ones((4, 6)), "gs_sum": np.ones(4), "active": np.array([3])}
    new = dict(old, gs_sum=old["gs_sum"] + 0.03)
    delta, gs = trial.compare_dict(old, new)
    assert delta == 0 and gs == pytest.approx(0.03)
    with pytest.raises(AssertionError):
        trial.compare_dict(old, dict(new, humrel=np.array([1.0e-8 + 1.0e-14])))
    with pytest.raises(AssertionError):
        trial.compare_dict(old, dict(new, active=np.array([4])))
    with pytest.raises(ValueError):
        trial.compare_dict(old, dict(new, obs=old["obs"] + 1.0e-5))
    with pytest.raises(ValueError):
        trial.compare_dict(old, dict(new, roots=np.ones((4, 11))))


def test_segmented_state_passed_through_all_sixteen_boundaries():
    from typing import NamedTuple

    class State(NamedTuple):
        clock: object
        carry: object

    class Days(NamedTuple):
        end_clock: object
        new_year: object

    n = 48 * 365
    case = SimpleNamespace(
        site=None, params=np.ones(4), days=Days(35040 + np.arange(1, n + 1) * 48, np.arange(n) % 365 == 0)
    )
    start = State(35040, 1)
    ground = np.arange(n * 11).reshape(n, 11)

    class Spy:
        calls = 0

        def run(self, name, fn, site, state, params, days, p, norm, lagged, flags):
            k = self.calls
            assert name == "strict" and fn.keywords["signed"] is False
            assert len(days.end_clock) == trial.BLOCK and days.new_year.sum() == 3 and days.new_year[0]
            assert state.carry == 2**k
            np.testing.assert_array_equal(lagged, ground[k * trial.BLOCK : (k + 1) * trial.BLOCK])
            np.testing.assert_array_equal(flags, [False, True])
            self.calls += 1
            return (State(days.end_clock[-1], state.carry * 2), (days.end_clock, lagged)), {"cpu_s": 1.0}

    spy = Spy()
    end, values, times = trial.run_segments(spy, case, None, None, start, ground, "uptake", "strict")
    assert end.clock == 876000 and end.carry == 2**16 and spy.calls == len(times) == 16
    np.testing.assert_array_equal(values[0], case.days.end_clock)
    np.testing.assert_array_equal(values[1], ground)
    with pytest.raises(ValueError):
        trial.run_segments(spy, case, None, None, start, ground[:12], "uptake", "strict")


def test_root_prefix_uses_full_six_years_even_with_later_difference():
    n = trial.probe.trace.DAYS
    truth = dict(clock=np.arange(n), obs=np.ones((n, 6)), roots=np.ones((n, 11)))
    steps = np.ones((n, 48))
    short = dict(**truth, humrel=steps, qsurf=steps, gpp=steps, active=steps > 0)
    h = np.concatenate((steps, np.zeros_like(steps)))
    assert trial.prefix_control(short, truth, h, h, h, h > 0) == 0
    h[n - 1, -1] = 0
    with pytest.raises(AssertionError):
        trial.prefix_control(short, truth, h, h, h, h > 0)


def test_long_attempt_grid_includes_every_failure(tmp_path):
    doc = dict(sites={})
    for site in trial.long.MAIN:
        root = tmp_path / site
        root.mkdir()
        f = root / "reference.npz"
        f.write_bytes(b"synthetic")
        forecasts = {k: {m: dict(status="failed", reason="physical") for m in trial.MODES} for k in trial.BACKENDS}
        doc["sites"][site] = dict(reference=trial.sha(f), forecasts=forecasts, overlap=dict.fromkeys(trial.MODES))
    assert trial.evidence(doc, tmp_path) == dict(total=64, ok=0, failed=64, max_abs=None)
    del forecasts["strict"]["uptake"]
    with pytest.raises(ValueError, match="grid"):
        trial.evidence(doc, tmp_path)
