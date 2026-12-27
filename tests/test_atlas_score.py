"""Known growth curves and failures, no access to real targets."""

import numpy as np
import pytest

from research.monthly_coarse_graining import atlas_score as score


def forecast(x):
    return dict(annual=x, negative_days=0, wall=1.0)


def test_matching_and_growth_windows():
    z = np.zeros((50, 6))
    x = z.copy()
    x[:, 0] = np.arange(1.0, 51.0)
    x[:, 1] = -2 * np.arange(1.0, 51.0)
    d = score.pair(z, x)
    assert d["mae_AGB"] == 25.5
    assert d["net5_mae_AGB"] == 5
    assert d["late_net_bias_BGB"] == -30
    assert d["end_abs_BGB"] == 100
    assert d["late_net_low_BGB"] == 1
    assert d["late_mae_AGB"] == 43.0
    step = z.copy()
    step[:, 1] = 1.0
    assert np.isclose(score.pair(z, step)["net5_mae_BGB"], 1 / 46)
    assert score.pair(z, step)["late_net_abs_BGB"] == 0.0


def test_per_model_vs_paired():
    def row(x, y, ref):
        return dict(
            soil=1,
            compact=ref,
            native=dict(reason="not sampled"),
            models={"old": {"signed": x, "strict": x}, "new": {"signed": y, "strict": y}},
        )

    a, b, c = [forecast(np.full((50, 6), float(x))) for x in [1, 2, 12]]
    missing = dict(reason="no weather")
    reject = dict(reason="checked failure")
    rows = {"a": row(a, b, b), "b": row(reject, c, b), "c": row(c, b, missing)}
    table, lines = score.rows_for_table(rows, ["old", "new"])
    assert len(lines) == 24
    assert table["native"]["strict"]["common"] == []
    g = table["compact"]["signed"]
    assert g["total"] == 3 and g["with_reference"] == 2 and g["common"] == ["a"]
    assert g["models"]["new"]["paired"] == 2 and g["models"]["new"]["success"] == 3
    assert g["models"]["old"]["failed"] == {"checked failure": 1}
    assert g["models"]["new"]["own"]["mae_AGB"] == 5
    assert g["models"]["new"]["joint"]["mae_AGB"] == 0
    assert g["contrasts"]["old"]["mae_AGB"]["improved"] == 1
    with pytest.raises(ValueError):
        score.contrast({"a": {}}, {"b": {}})


def test_blocked_before_target_access(tmp_path):
    excluded = next(s for s, x in score.plan.ROWS.items() if x["role"] == "test")
    for s in [excluded, score.plan.TRAIN[0]]:
        with pytest.raises(ValueError, match="development references only"):
            score.references(tmp_path, s, {})
