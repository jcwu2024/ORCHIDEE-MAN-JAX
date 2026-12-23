"""Annual aggregates use accepted paired sites and may never cancel opposite residuals."""

import numpy as np
import pytest

from research.monthly_coarse_graining import large_annual as view


def fixture():
    ref = np.full((50, 6), 200.0)
    process = np.ones((50, 4))

    def site(s, sign):
        pred = ref + np.arange(1, 51)[:, None] * sign
        return dict(physical=s, target=ref, series=dict(strict=(pred, process), signed=(pred, process)))

    models = {k: {s: site(s, sign) for s, sign in zip("abc", (1, -1, 4), strict=True)} for k in view.KEYS}
    models[view.KEYS[-1]]["c"]["series"]["strict"] = (None, None)
    return models


def test_exclude_whole_trajectories_without_hiding_signed_alternative():
    data = fixture()
    common, rows = view.summarize(data, "abc", "strict")
    assert common == ["a", "b"] and len(rows) == 4 * 50
    for r in rows:
        assert (r["eligible"], r["n"]) == (3, 2)
        assert r["mae_AGB"] == r["year"] - 1960 and r["bias_AGB"] == 0
        assert r["ref_BGB"] == 200 and r["mae_humrel"] == 1
    other, signed = view.summarize(data, "abc", "signed")
    assert other == list("abc") and signed[-1]["mae_NPP"] == 100
    means = []
    for key in view.KEYS:
        for mode, n in (("strict", 2), ("signed", 3)):
            for label, (start, end) in view.score.WINDOWS.items():
                errors = {}
                for field in view.res.MEASURES:
                    if field.startswith("persistent_"):
                        continue
                    factor = (0 if n == 2 else 4 / 3) if field.startswith("bias_") else (1 if n == 2 else 2)
                    errors[field] = 1 if field[4:] in view.score.PROCESS else factor * ((start + end) / 2 - 1960)
                means.append(dict(model=key, mode=mode, group="long_four", period=label, ok=n, **errors))
    view.check_windows(rows + signed, means)
    with pytest.raises(ValueError, match="calendar"):
        view.check_windows(rows[1:] + signed, means)
    means[0]["mae_AGB"] += 10
    with pytest.raises(AssertionError):
        view.check_windows(rows + signed, means)


def test_missing_station_and_reference_change_are_not_forecast_failures():
    data = fixture()
    data[view.KEYS[2]]["b"]["physical"] = "other"
    with pytest.raises(ValueError, match="reference"):
        view.summarize(data, "abc", "strict")
    del data[view.KEYS[2]]["b"]
    with pytest.raises(ValueError, match="roster"):
        view.summarize(data, "abc", "strict")
