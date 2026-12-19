import numpy as np
import pytest

from research.monthly_coarse_graining import optical_check as check


def test_layer_partition_signed_absolute_and_area_effect():
    truth = {"layers": np.array([6, 6, 6, 7]), "gpp": np.array([1.0, 2.0, 3.0, 4.0])}
    prediction = {"layers": np.array([6, 5, 7, 7]), "gpp": np.array([0.9, 1.2, 3.5, 4.2])}
    area = np.array([0.9, 1.9, 3.0, 4.2])
    groups = check.layer_partition(truth, prediction, area)
    assert groups["same"]["days"] == 2
    assert groups["same"]["gap"] == pytest.approx(-0.1)
    assert groups["same"]["absolute_gap"] == pytest.approx(0.3)
    assert groups["too_few"]["gap"] == pytest.approx(0.8)
    assert groups["too_few"]["area_lift"] == pytest.approx(0.7)
    assert groups["too_many"]["overestimated"] == pytest.approx(0.5)
    assert groups["too_many"]["area_lift"] == pytest.approx(-0.5)


def test_events_and_uncrossed_prefix():
    n = 365 * 2
    clock = 35040 + 48 * np.arange(1, n + 1)
    table = np.linspace(0.0, 2.0, 21)
    fields = dict(
        lai=np.full(n, 0.51),
        layers=np.full(n, 6),
        gpp=np.ones(n),
        leaf=np.full(n, 10.0),
        leaf_end=np.full(n, 10.0),
        allocation=np.zeros(n),
        draw=np.zeros(n),
        credit=np.zeros(n),
        dead=np.zeros(n),
        turnover=np.zeros(n),
    )
    prediction = {k: v.copy() for k, v in fields.items()}
    report = check.summarize(clock, table, fields, prediction, prediction["gpp"])
    assert report["events"]["first_wrong"] is None
    assert report["events"]["first_fifth"] is None
    assert report["windows"]["before_sixth_loss"]["days"] == n
    assert report["fifth_days"] == 0
    assert report["windows"]["first611"]["days"] == 611

    prediction["lai"][12] = 0.49
    prediction["layers"][12] = 5
    prediction["gpp"][12] = 0.6
    report = check.summarize(clock, table, fields, prediction, fields["gpp"])
    assert report["events"]["first_wrong"]["total_day"] == 13
    assert report["events"]["first_fifth"]["clock"] == clock[12]
    assert report["windows"]["before_sixth_loss"]["days"] == 12
    assert report["gpp"]["groups"]["too_few"]["gap"] == pytest.approx(0.4)


def test_error_stats_do_not_cancel_absolute_error():
    summary = check.error_stats(np.array([0.3, 0.3]), np.array([0.1, 0.5]))
    assert summary["bias"] == pytest.approx(0.0)
    assert summary["mae"] == pytest.approx(0.2)


def test_training_schedule_rejects_changed_example_order():
    info = dict(
        starting="receipt",
        network="network",
        days=8760,
        epochs=1,
        batch=1,
        rate=1e-4,
        emphasis=1.0,
        arms=["base", "vc90"],
        completed=2,
        experiment={"training": "label", "block": 2190},
        history=[
            {"step": 1, "epoch": 1, "examples": [{"key": ["189.0-093.0", "base"]}]},
            {"step": 2, "epoch": 1, "examples": [{"key": ["189.0-093.0", "vc90"]}]},
        ],
    )
    check.matched_schedule(info, info)
    changed = info | {
        "history": [
            {"step": 1, "epoch": 1, "examples": [{"key": ["189.0-093.0", "vc90"]}]},
            {"step": 2, "epoch": 1, "examples": [{"key": ["189.0-093.0", "base"]}]},
        ],
    }
    with pytest.raises(ValueError, match="matched training arm"):
        check.matched_schedule(info, changed)
