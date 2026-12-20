import numpy as np
import pytest

from research.monthly_coarse_graining import intraday_audit as study


def test_overlap_goes_to_gate_and_darkness_is_ignored():
    sw = np.zeros((3, 48))
    sw[:, 8:14] = 20
    a = np.ones_like(sw)
    b = a.copy()
    b[0, 8] = 0
    b[1, 9] = 0.9
    b[2, 0] = 0
    groups, size = study.day_partition(sw, a, b)
    np.testing.assert_array_equal(np.stack(list(groups.values())), np.eye(3, dtype=bool))
    np.testing.assert_array_equal(size, [1, 1, 0])
    ref = {
        "any_gate": dict(affected=1, error_abs=6, error_abs_here=1),
        "any_size01": dict(affected=2, error_abs=6, error_abs_here=3),
    }
    obs = np.zeros((3, 6))
    forecast = np.array([1.0, -2.0, 3.0])
    rows = study.check_steps(sw, dict(humrel=a, obs=obs), dict(humrel=b, obs=obs), forecast, ref)
    assert [r["error_abs_here"] for r in rows] == [1, 2, 3]
    with pytest.raises(ValueError, match="does not reproduce"):
        study.check_steps(sw, dict(humrel=a, obs=obs), dict(humrel=b, obs=obs), -forecast * 2, ref)


def test_station_weighted_shares_do_not_count_unavailable_predictions():
    rows = [
        dict(site=str(i), high="a", low="b", event="any_gate", day_fraction=0.1, error_abs=e, error_fraction=f)
        for i, (e, f) in enumerate(((1, 0.1), (20, 0.2), (0, None), ("", "")))
    ]
    first = study.fractions(rows)[0]
    assert first["stations"] == 3 and first["error_fraction_n"] == 2
    assert first["error_fraction_mean"] == pytest.approx(0.15)
    assert first["error_fraction_maxsite"] == "1"
    with pytest.raises(ValueError, match="duplicate"):
        study.fractions([*rows, rows[0]])


def test_first_step_differences_retain_sign_and_tiny_changes():
    keys = ("gsmean", "transpir", "wet", "bare", "temp_sol", "humrel", "qsurf", "gpp")
    high = {k: np.zeros((2, 48)) for k in keys}
    low = {k: v.copy() for k, v in high.items()}
    low["humrel"][1, :2] = [1e-12, 0.1]
    row = study.first_flux(high, low)
    assert row["humrel_first"] == 49 and row["humrel_delta"] == -1e-12
    assert row["humrel_above_1e_minus_8"] == 50 and row["transpir_first"] is None


def test_duplicate_or_inconsistent_counts_rejected():
    r = dict(site="s", group="all", high="a", low="b", boundary="all", **{k: 0 for k in study.STATS})
    assert study.aggregate([r])[0]["observed"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        study.aggregate([r, r])
    with pytest.raises(ValueError, match="inconsistent"):
        study.aggregate([dict(r, lost_after=1)])
