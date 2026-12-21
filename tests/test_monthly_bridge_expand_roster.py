import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_expand as b


def fixture():
    keys = [f"s{i:02d}" for i in range(56)]
    values = dict(zip(keys, np.random.default_rng(111).normal(size=(56, 5)), strict=True))
    anchors = keys[:8]
    order, d, mean, scale, z = b.climate.rank(values, anchors, 4)
    rows = [
        dict(
            site=k, values=values[k], rank=order.index(k) + 1 if k in order else 0, distance=d.get(k), standardized=z[k]
        )
        for k in keys
    ]
    return dict(population=rows, order=order, anchors=anchors, population_mean=mean, population_sd=scale)


def test_ranking_keeps_the_four_six_year_controls_separate():
    previous = fixture()
    rows, order = b.extend(previous)
    assert len(rows) == 56 and len(order) == 12
    assert set(order).isdisjoint(previous["order"] + previous["anchors"])
    assert {r["site"] for r in rows if r["role"] == "expand"} == set(order)
    assert {r["site"] for r in rows if r["role"] == "six_year_transfer"} == set(previous["order"])
    assert [r["site"] for r in sorted(rows, key=lambda r: r["rank"]) if r["rank"] > 4] == order
    assert sum(r["rank"] > 0 for r in previous["population"]) == 4


def test_ranking_rejects_wrong_prefix_and_mutated_weather():
    original = fixture()
    original["order"].reverse()
    with pytest.raises(ValueError, match="reserved four"):
        b.extend(original)
    original = fixture()
    original["population"][0]["standardized"][0] += 1.0
    with pytest.raises(AssertionError):
        b.extend(original)
