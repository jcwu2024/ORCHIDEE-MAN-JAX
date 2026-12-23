"""Exercise the evaluation entry without station files, controls or fitted weights."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import large_eval as ev
from research.monthly_coarse_graining import large_eval_core as core


def success(days, signed, params):
    return dict(
        days=days,
        signed=signed,
        status="ok",
        parameters=params.tolist(),
        first_day_clock=48,
        last_clock=days * 48,
        carbon_valid_prefix_days=days,
        closure={"x": 0.0},
        negative_days=0,
    )


def test_failures_do_not_produce_scores_or_hide_broken_executables():
    row = dict(status="failed", phase="checked", reason="bad transition", days=365, signed=False, last_clock=None)
    assert not ev.admissible(row, None, None, False, 365)
    for change in (dict(phase="build"), dict(phase="call"), dict(diagnostics_error="failed"), dict(last_clock=1)):
        with pytest.raises(ValueError):
            ev.admissible(dict(row, **change), None, None, False, 365)
    valid = success(365, False, np.ones(4))
    valid["negative_days"] = 1
    with pytest.raises(ValueError):
        ev.admissible(valid, np.zeros((365, 6)), True, False, 365)


def test_short_prefix_checks_masks_even_when_close():
    x = np.ones((ev.ref.DAYS, 6))
    y = x[: ev.ref.PROBE_DAYS].copy()
    assert ev.common_prefix(y, x)["max_abs"] == 0
    y[1, 0] = 0.0
    x[1, 0] = 1.0e-12
    with pytest.raises(AssertionError):
        ev.common_prefix(y, x)
    x[1, 0] = 0
    y[100, 3] = 2.0
    with pytest.raises(AssertionError):
        ev.common_prefix(y, x)


def test_real_scoring_and_archives_with_fake_forecast(tmp_path, monkeypatch):
    params = np.ones(4)
    case = SimpleNamespace(params=params, site=SimpleNamespace(arjv=1.2))
    site = ev.ref.SITES[0]

    def obs(mult, n):
        return np.column_stack([(j + 1) * np.full(n, mult, np.float64) for j in range(6)])

    truth = obs(1.0, ev.ref.DAYS)
    mixed = {k: obs(ev.ref.daily_labels.ARMS[k][0], ev.ref.PROBE_DAYS) for k in ev.ref.ARMS}

    class Forecast:
        def forecast(self, c, *, signed):
            n = ev.ref.DAYS if c is case else ev.ref.PROBE_DAYS
            if not signed and (n == ev.ref.DAYS or c.params[0] < 1):
                return (
                    dict(
                        days=n,
                        status="failed",
                        phase="checked",
                        reason="bad transition",
                        signed=False,
                        parameters=c.params.tolist(),
                        last_clock=None,
                    ),
                    None,
                    None,
                )
            return success(n, signed, c.params), obs(c.params[0], n), True

    def intervention(case, arm):
        return SimpleNamespace(params=case.params * ev.ref.daily_labels.ARMS[arm])

    monkeypatch.setattr(ev.ref, "physical", lambda *a: (case, dict(obs=truth)))
    monkeypatch.setattr(ev.ref, "probes", lambda *a: (mixed, dict(controls=True)))
    monkeypatch.setattr(ev.ref, "intervention", intervention)
    monkeypatch.setattr(core, "process_errors", lambda field, z: np.zeros((50, 4)))
    folder = tmp_path / site
    pin = ev.site_result(None, folder, site, {}, Forecast(), {})
    row, _ = ev.store.sealed(folder, pin)
    strict, signed = (row["modes"][k] for k in ev.score.MODES)
    assert strict["outcome"] is strict["response"] is None
    assert strict["calls"]["mixed_lo"]["status"] == "failed"
    assert strict["calls"]["base"]["status"] == "ok"
    assert signed["response"]["score"]["D"] == 0.0
    assert ev.score.choice_counts([signed["response"]], "own")["changed"]["correct"] == 2
    assert signed["outcome"]["late"]["mae_GPP"] == 0
    assert signed["prefix"]["max_abs"] == 0.0
    result = ev.ref.pkg.read_npz(folder / "strict.npz", strict["checksum"])
    assert set(result) == {"probe_base", "probe_mixed_hi"}
