"""Check the reference for each comparison of station counts or coverage."""

import pytest

from research.monthly_coarse_graining import scale_figure as fig


def inputs():
    budget = dict(pre=dict(steps=1460), short=dict(steps=730))
    sites = [f"{i:03d}.0-099.0" for i in range(7)]
    models, scores, contrasts = {}, {}, {}
    for i, key in enumerate(fig.LABELS):
        scores[key] = i + 1
        dev = {s: dict(D=i + 1, A=2, B=3) for s in sites}
        models[key] = dict(strict=dict(planned=8, by_site=dev, D=dict(mean=i + 1), A=dict(mean=2), B=dict(mean=3)))
    for k, (a, b) in fig.PAIRS.items():
        delta = {s: dict(delta=scores[b] - scores[a]) for s in sites}
        contrasts[k] = dict(reference=a, candidate=b, strict=dict(dev=dict(metrics=dict(D=dict(by_site=delta)))))
    return dict(scope="all", controls=dict(equal_budget=budget), models=models, comparisons=contrasts)


def test_paired_site_effects():
    report = inputs()
    rows = fig.values(report)
    assert len(rows) == 56
    assert rows[0] == ("10A_short", "000.0-099.0", 1, 2, 3)
    report["comparisons"]["equal_updates"]["candidate"] = "expanded_short"
    with pytest.raises(ValueError, match="reversed"):
        fig.values(report)


def test_failed_station_is_not_dropped_silently():
    report = inputs()
    report["models"]["dense_A_short"]["strict"]["by_site"].popitem()
    with pytest.raises(ValueError, match="incomplete"):
        fig.values(report)
