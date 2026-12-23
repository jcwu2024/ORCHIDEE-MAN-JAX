"""Keep complete, contemporaneous training passes and the identical annual roster in the supplement."""

import pytest

from research.monthly_coarse_graining import large_learning_figure as fig


def test_timing_of_curves_and_annual_denominators():
    training, series = [], []
    for k in fig.STYLES:
        for phase, length in (("conditional", 18), ("joint", 9)):
            for i in range(1, length + 1):
                training.append(
                    dict(
                        cohort="P3",
                        model=k.split("-")[1],
                        phase=phase,
                        steps="5",
                        water="0.32",
                        carbon="0.11" if phase == "joint" else "NA",
                        cycle=i,
                    )
                )
        for year in range(1961, 2011):
            series.append(dict(model=k, mode="strict", year=year, n=3, eligible=4, mae_AGB="6", mae_BGB="2"))
    data = fig.extract(training, series, 5, 3, 4)
    assert data["P3-wide"]["water"] == [0.32] * 18
    assert data["P3-m96"]["carbon"] == [0.11] * 9
    assert data["P3-lstm"]["AGB"] == [6] * 50
    with pytest.raises(ValueError, match="training"):
        fig.extract(training[:-1], series, 5, 3, 4)
    with pytest.raises(ValueError, match="stations"):
        fig.extract(training, series, 5, 2, 4)
    with pytest.raises(ValueError, match="years"):
        fig.extract(training, series[1:], 5, 3, 4)
