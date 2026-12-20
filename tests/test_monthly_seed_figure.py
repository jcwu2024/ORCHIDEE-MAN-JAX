"""Synthetic plotting filters: an incomplete trial must not look like a full one."""

import pytest

from research.monthly_coarse_graining import seed_figure as figure


def inputs():
    return [
        dict(
            family=f,
            task=t,
            seed=str(s),
            backend=b,
            development_n="7",
            long_n="8",
            moved_at_base="1",
            base_ties="0",
            correct_at_base="6",
            D="0.09",
            B="0.18",
            T="0.25",
        )
        for f in figure.MODELS
        for t in figure.TASKS
        for s in figure.SEEDS
        for b in ("strict", "signed")
    ]


def test_strict_missing_and_signed_recovery():
    given = inputs()
    given[0].update(long_n="7", base_ties="1", correct_at_base="5")
    data = figure.extract(given, "strict")
    assert len(data) == 96
    assert [v for *_, v, n, ties in data[:4]] == [0.09, 0.18, None, None]
    assert [v for *_, v, n, ties in figure.extract(given, "signed")[:4]] == [0.09, 0.18, 0.25, 1]


def test_bad_repeats_do_not_enter_source():
    rows = inputs()
    with pytest.raises(ValueError):
        figure.extract(rows[1:], "strict")
    with pytest.raises(ValueError):
        figure.extract(rows + [rows[0]], "strict")
    rows[0]["D"] = "inf"
    with pytest.raises(ValueError):
        figure.extract(rows, "strict")
