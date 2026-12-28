"""Reconstructed year ends are supplementary, never synthetic daily or restart data."""

import pytest

from research.compact_physics.global_validation import anchors


def observations():
    return [
        dict(site="x", year="1961", metric=k, F_observed="2", F_lo="1", F_hi="3", J="1", delta="-1", source="record")
        for k in ("AGB", "BGB")
    ]


def test_only_known_physical_endpoints():
    data = observations()
    ok = anchors.rebuilt(data, {"x": "dev"})
    assert len(ok) == 2 and ok["x", 1961, "BGB"]["value"] == 2
    for bad in (
        [data[0]],
        data + data,
        [dict(data[0], year="2009"), data[1]],
        [dict(data[0], F_hi="1"), data[1]],
        [dict(data[0], delta="1"), data[1]],
    ):
        with pytest.raises(ValueError):
            anchors.rebuilt(bad, {"x": "dev"})
    with pytest.raises(ValueError):
        anchors.rebuilt(data, {"x": "test"})


def year_table():
    return [
        dict(
            site="x",
            role="train",
            year=y,
            clock=17520 * (y - 1960),
            **{
                p + "_end_" + k: str(v)
                for k in ("AGB", "BGB")
                for p, v in (
                    ("paper", 3 if y >= 2009 else ""),
                    ("C108", 1),
                    ("compact", 1 if y == 1961 else 0),
                    ("full", ""),
                )
            },
        )
        for y in range(1961, 2011)
    ]


def test_no_end_inference_or_duplicate_cold_growth():
    r = dict(site="x", role="train", status="completed", paper_annual="False", integrated="True", full_source="")
    pts = anchors.rebuilt(observations(), {"x": "train"})
    yrs = year_table()
    endpoints = anchors.endpoints(r, yrs, pts)
    assert len(endpoints) == 6
    rates = anchors.growth(endpoints)
    assert len(rates) == 4
    assert {x["years"] for x in rates} == {1, 49}
    assert {x["start"] for x in rates} == {1961, 2009}
    assert not any("full" in x for x in rates)
    t = next(x for x in rates if x["years"] == 49)
    assert t["reference"] == 1 and t["compact"] == -1 and t["compact_delta"] == -2 and t["compact_opposite"]
    assert t["origin"] == "reconstructed-original"
    yrs[0]["C108_end_AGB"] = 0
    with pytest.raises(ValueError):
        anchors.endpoints(r, yrs, pts)


def test_missing_model_cannot_be_assumed_zero():
    r = dict(site="x", role="train", status="physical_exit", paper_annual="", integrated="False", full_source="")
    pts = anchors.rebuilt(observations(), {"x": "train"})
    yrs = year_table()
    with pytest.raises(ValueError):
        anchors.endpoints(r, yrs, pts)
    for y in yrs:
        y["compact_end_AGB"] = y["compact_end_BGB"] = ""
    rows = anchors.growth(anchors.endpoints(r, yrs, pts))
    assert all("compact" not in x for x in rows)
    assert not anchors.describe(rows)
