import pytest

from research.monthly_coarse_graining import bridge_soil_figure as plot


def test_fixed_sources_cover_both_seeds_and_same_zero_response():
    values = plot.observations(*plot.load_pairs())
    assert len(values) == len(set(t[:4] for t in values)) == 32
    assert all(r[4] == 58 and r[-1] is None for r in values if r[0] == "level")
    responses = [r for r in values if r[0] == "response"]
    assert {r[-1] for r in responses} == {0.0302796619524}
    assert all(r[5] > r[-1] for r in responses if r[2] == "free")
    assert all(r[5] < r[-1] for r in responses if r[2] == "day")


def test_changed_reference_or_denominator_rejected():
    a, b = plot.load_pairs()
    q = plot.one(b, mode="paired", condition="free", metric="level", reference="old", window="late", seed=43)
    q["common"] = "57"
    with pytest.raises(ValueError, match="coverage"):
        plot.observations(a, b)
    q["common"] = "58"
    q["baseline"] = "0.08"
    with pytest.raises(ValueError, match="reference"):
        plot.observations(a, b)
