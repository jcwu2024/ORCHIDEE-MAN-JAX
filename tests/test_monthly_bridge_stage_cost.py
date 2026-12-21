import pytest

from research.monthly_coarse_graining import bridge_stage_cost as cost


def test_records_require_same_origin_and_four_treatments():
    r = dict(runtime="cpu", physics="p", source="s", initial="i", arms=["base"], order="x")
    cost.match([r] * 4, ["order"])
    with pytest.raises(ValueError):
        cost.match([r] * 3, ["order"])
    with pytest.raises(ValueError):
        cost.match([r] * 3 + [dict(r, order="y")], ["order"])


def test_run_cost_absent_interruption_and_denominator():
    rows = dict(runs=[])
    r = dict(cpu_s=30.0, wall_s=31.0, peak_mib=100.0, cpu=2)
    cost.append_run(rows, r, "original", 43, "run", steps=5, days=365, work=25.0, clipped=3)
    assert rows["runs"][0]["days_per_update_cpu_s"] == 365 / 25
    assert rows["runs"][0]["resumed"] == 0
    with pytest.raises(ValueError):
        cost.append_run(rows, r, "original", 43, "run", steps=5, days=365, work=31.0)
    with pytest.raises(ValueError):
        cost.append_run(rows, r, "original", 43, "run", steps=5, clipped=6)


def test_pair_epoch_equal_station_metrics_and_exposure():
    rows = []
    for i in range(58):
        examples = [dict(key=[i, a], years=24 if i < 8 else 6, stats=[0.0] * 9) for a in range(5)]
        rows.append(
            dict(
                epoch=1,
                examples=examples,
                loss=1.0,
                original=0.7,
                smooth_B=0.1,
                smooth_D=0.2,
                A=i,
                B=0.0,
                D=0.0,
                norm=0.5 if i < 10 else 1.5,
                update=0.1,
                base_repeat=0.0,
                cotangent_norm=0.3,
                wall_s=2.0,
                cpu_s=1.0,
                extra_forward=dict(cpu_s=0.1),
            )
        )
    result = cost.pair_epoch(rows, 1, "joint", 43)
    assert result["A"] == 28.5 and result["clipped"] == 48 and result["days"] == 365 * 2460
    with pytest.raises(ValueError):
        cost.pair_epoch(rows[:-1], 1, "joint", 43)
    with pytest.raises(ValueError):
        cost.pair_epoch(rows[:-1] + [rows[1]], 1, "joint", 43)
