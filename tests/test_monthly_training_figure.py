import pytest

from research.monthly_coarse_graining import training_figure as figure


def ledger():
    return [
        dict(
            run=pattern.format(y),
            status="passed",
            cpus="10",
            years=y,
            mode=mode,
            block=block,
            system="Windows",
            platform="cpu",
            batch=1,
            repeat=5 if y == 6 else 3,
            reference="legacy6b1" if y == 6 else f"serial{y}b1",
            max_diff=1e-14,
            step_min_s=2,
            step_s=3,
            step_max_s=9,
            process_peak_mib=1536,
            run_sha="x",
        )
        for y in figure.YEARS
        for pattern, mode, block, _ in figure.METHODS
    ]


def test_fixed_matched_series():
    results = figure.select(ledger()[::-1])
    assert [r["years"] for r in results] == [6] * 3 + [24] * 3 + [48] * 3
    assert [r["n"] for r in results] == [5] * 3 + [3] * 6
    assert results[-1]["peak_gib"] == 1.5 and results[-1]["max_s"] == 9
    assert [r["run"] for r in results[-3:]] == ["serial48b1", "block48b1", "stream48core10"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("cpus", "12"),
        ("status", "failed"),
        ("reference", "other"),
        ("step_s", 1),
        ("max_diff", 1e-7),
        ("step_max_s", float("inf")),
    ],
)
def test_reject_mixed_or_invalid_measurements(key, value):
    rows = ledger()
    rows[-2][key] = value
    with pytest.raises(ValueError):
        figure.select(rows)
