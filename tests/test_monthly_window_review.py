from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import window_review as w


def test_separate_training_roots(tmp_path):
    folder, suffix = w.locations(tmp_path, "core29", "short")
    new, tag = w.locations(tmp_path, "expanded", "extended")
    assert new != folder and suffix.parts == ("short",) and tag.parts == ("expanded", "extended")


def demo(tmp_path):
    init = SimpleNamespace(clock=35040, plant=SimpleNamespace(carbon=np.zeros(12)))
    case = SimpleNamespace(state=init, days=SimpleNamespace(end_clock=np.array([35088, 35136])))
    obs = np.ones((2, 6), dtype=float)
    obs[:, 0] = 3
    d = dict(obs=obs, clock=case.days.end_clock, active=np.ones(2), min_q=np.ones(2), min_soil=np.ones(2) * 290)
    for i, k in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        d["carbon." + k] = obs[:, i]
    d.update(
        {
            "carbon.live_carbon": np.array([1.0, 2.0]),
            "carbon.death": np.zeros(2),
            "carbon.turnover": np.zeros(2),
            "carbon.valid": np.array([True, True]),
        }
    )
    final = SimpleNamespace(clock=35136, plant=SimpleNamespace(carbon=np.r_[2.0, np.zeros(11)]))
    tag = dict(status="ok", negative=[], **w.daily_run.audit(d, init, final))
    tag.update(
        daily=w.package.save_npz(tmp_path / "base.npz", d),
        final=w.package.save_npz(
            tmp_path / "base-end.npz", {"column.clock": final.clock, "column.plant.carbon": final.plant.carbon}
        ),
    )
    return case, tag


def test_daily_recheck_valid_and_corrupt(tmp_path):
    case, tag = demo(tmp_path)
    assert w.prediction(tmp_path, "base", tag, case, "strict")[0]["obs"].shape == (2, 6)
    tag["closure"]["live_gC"] = 1.0
    with pytest.raises(ValueError, match="audit"):
        w.prediction(tmp_path, "base", tag, case, "strict")
    tag["closure"]["live_gC"] = 0.0
    case.days.end_clock[1] += 1
    with pytest.raises(AssertionError):
        w.prediction(tmp_path, "base", tag, case, "strict")


def test_model_failure_has_no_score(tmp_path):
    row = dict(status="failed", reason="physical gate")
    assert w.prediction(tmp_path, "base", row, None, "strict") == (None, None, row)
    with pytest.raises(ValueError, match="failure"):
        w.prediction(tmp_path, "base", dict(row, daily="false success"), None, "strict")
