"""Prevent incomplete or mislabeled windows from appearing as fully paired."""

import json

import pytest

from research.monthly_coarse_graining import window_figure as fig


def inputs():
    def sample(n):
        return dict(
            n=n,
            by_site={f"{i:03d}.0-099.0": dict(before=2, after=1) for i in range(n)},
            before=dict(mean=2),
            after=dict(mean=1),
            relative_pct=-50,
        )

    def channels(n):
        return {k: sample(n) for k in fig.CHANNELS}

    data = dict(
        long=dict(
            periods=dict(future24=sample(8)),
            annual={str(y): sample(8) for y in range(1963, 2011)},
            channels=channels(8),
        ),
        dev=dict(metrics=dict(D=sample(7)), channels=dict(D=channels(7))),
    )
    pair = dict(reference="core29_short", candidate="core29_extended", requires_time=True, strict=data)
    return dict(comparisons=dict(length29=pair), controls=dict(length29=dict(extended=400)))


def test_pair_identity_and_failures():
    record = inputs()
    rows = fig.extract(record, 29)
    assert len(rows) == 8 + 7 + 48 + 12
    assert rows[8 + 7] == ("c", "1963", 2, 1)
    obj = record["comparisons"]["length29"]
    obj["strict"]["dev"]["metrics"]["D"]["n"] -= 1
    with pytest.raises(ValueError, match="incomplete"):
        fig.extract(record, 29)
    obj["candidate"] = "expanded_extended"
    with pytest.raises(ValueError, match="unpaired"):
        fig.extract(record, 29)


def test_change_direction_and_digest(tmp_path):
    record = inputs()
    record["comparisons"]["length29"]["strict"]["long"]["channels"]["GPP"]["relative_pct"] *= -1
    with pytest.raises(AssertionError):
        fig.extract(record, 29)
    (tmp_path / "run.json").write_text(json.dumps(record))
    (tmp_path / "complete.json").write_text(json.dumps({"run": "changed"}))
    with pytest.raises(ValueError, match="changed analysis"):
        fig.sealed(tmp_path)
