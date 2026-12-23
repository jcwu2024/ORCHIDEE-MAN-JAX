"""Validate the plotted paired denominators and sensitivity intervals from numeric summaries."""

import pytest

from research.monthly_coarse_graining import large_figure as fig


def test_plot_rejects_incomparable_samples_or_unmatched_influence_intervals():
    pair = dict(
        mode="strict",
        period="late",
        before_model="P3-m48",
        after_model="P3-m96",
        group="long",
        paired="4",
        total="6",
        delta="-.1",
        loo_min="-.2",
        loo_max=".05",
    )
    a = dict(pair, metric="mae_AGB")
    b = dict(pair, metric="mae_BGB")
    assert fig.contrasts([a, b], False)["M96"]["AGB"]["N"] == 6
    with pytest.raises(ValueError):
        fig.contrasts([a, dict(b, paired="3")], False)
    with pytest.raises(ValueError):
        fig.contrasts([a, dict(b, loo_max="-.15")], False)
    s = dict(model="P3-m96", site="s", mode="strict", status="failed")
    counts = fig.counts([s, dict(s, mode="signed", status="ok")], [s])
    assert counts["P3-m96"] == dict(strict=1, signed=0, total=1)
    with pytest.raises(ValueError):
        fig.counts([s, s], [s])
