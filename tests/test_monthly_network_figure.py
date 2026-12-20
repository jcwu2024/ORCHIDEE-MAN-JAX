"""The cross-network figure retains the fixed denominators, failures and ties."""

import pytest

from research.monthly_coarse_graining import network_figure as figure


def rows():
    return [
        dict(
            family=model,
            trial=name,
            backend="strict",
            pre_cpu_s=3600,
            joint_cpu_s=1800,
            development_n=7,
            changed_n=14,
            D=0.07,
            B=0.1,
            base_ties=0,
            long_n="" if name.startswith("10") else "8",
            T="" if name.startswith("10") else ".23",
            moved_at_base=2,
            chosen_true=9,
        )
        for name in figure.NAMES
        for model in figure.MODELS
    ]


def test_registered_comparison_has_no_ten_site_extrapolation():
    data = figure.extract(rows())
    assert len(data) == 6 * 28
    assert sum(x[-1] == "unplanned" for x in data) == 8
    assert {v for k, _, _, v, _ in data if k == "miss"} == {5}
    assert {v for k, _, _, v, _ in data if k == "cost"} == {1.5}


def test_ties_and_failures_stay_visible():
    inputs = rows()
    inputs[0].update(base_ties=1)
    inputs[-1].update(development_n=6, changed_n=12, long_n=7)
    data = figure.extract(inputs)
    assert sum(x[-1] == "incomplete" for x in data) == 6
    assert sum(x[-1] == "unplanned" for x in data) == 8


def test_invalid_group_or_intervention_denominator_fails():
    with pytest.raises(ValueError):
        figure.extract(rows()[1:])
    a = rows()
    a[-1].update(changed_n=13)
    with pytest.raises(ValueError):
        figure.extract(a)
