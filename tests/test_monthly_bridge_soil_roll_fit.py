import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_soil_roll_fit as m


def test_history_checks_contrast_and_clipping():
    x = np.ones((3, len(m.roll.FIELDS)))
    x[0, -2] = 1.1
    assert m.stats(x, "daily")["clipped"] == 1
    assert m.stats(x, "roll")["max_gradient"] == 1.1
    with pytest.raises(AssertionError):
        m.stats(x, "paired")
    x[:, 0] = 11 / 8
    assert m.stats(x, "paired")["response_z"] == 1
    with pytest.raises(ValueError):
        m.stats(x, "unknown")
    x[0, -1] = np.nan
    with pytest.raises(ValueError):
        m.stats(x, "paired")


def test_repeated_first_trials_and_reject_duplicates():
    first = dict(length=20, mode="roll", receipt={"history": "same", "state": "same"})
    p = dict(trials=[first, dict(first, length=73)])
    assert m.warm_start(p, "roll") == first["receipt"]
    with pytest.raises(ValueError):
        m.warm_start(p, "daily")
    p["trials"].append(first)
    with pytest.raises(ValueError):
        m.warm_start(p, "roll")


def test_numerically_close_but_switched_roots_and_light():
    f = m.fit.day.Prediction(*[np.zeros(4) for _ in m.fit.day.Prediction._fields])
    assert m.control.compare(f, f) == dict(max_error=0.0, elements=36)
    for k, t in (("roots", 0.0), ("wet", 0.0), ("profile", 0.0), ("h", 1e-8)):
        y = f._replace(**{k: np.full(4, t)})
        z = f._replace(**{k: np.full(4, t + 1e-12)})
        with pytest.raises(AssertionError):
            m.control.compare(y, z)


def test_restored_state_validates_adam_count_and_weight_fingerprint(tmp_path):
    initial = m.fit.state0(43)
    cp = m.fit.save_state(tmp_path / "cp.npz", initial)
    loaded = m.read_state(tmp_path, dict(checkpoint=cp), initial, 0)
    assert m.fit.fingerprint(loaded) == m.fit.fingerprint(initial)
    with pytest.raises(ValueError):
        m.read_state(tmp_path, dict(checkpoint=cp), initial, 1)
    with pytest.raises(ValueError):
        m.read_state(tmp_path, dict(checkpoint=dict(cp, weights="wrong")), initial, 0)
