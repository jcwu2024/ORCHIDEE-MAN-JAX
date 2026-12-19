"""Synthetic tests for independent long-forecast identity and prefix gates."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import confirm_protocol
from research.monthly_coarse_graining import forward_run as study


def fixture(index=0):
    site = "sample"
    trial = confirm_protocol.trial(index)
    mixed, tag = study.design(index)
    row = dict(site=site, status="admitted", case="six", arms={k: k + "sha" for k in trial["multipliers"]})
    r = dict(roster=dict(rows=[{}] * index + [row]), trials={site: trial}, method="metric")
    q = np.array([0.99, 1.01, 0.97, 1.02])
    params = np.array([55.0, 0.04, 0.2, 15.0])
    item = dict(
        arm=mixed,
        seed=trial["seeds"][mixed],
        noise=1,
        status="ok",
        expected=trial["multipliers"][mixed],
        physical_parameters=(params * q).tolist(),
        archive="digest",
        diagnostics=dict(q=q.tolist()),
    )
    return r, dict(sites={site: dict(case="six", baseline=params.tolist(), results={tag: item})})


def test_original_order_retained_and_no_replacement():
    assert [study.design(i)[0] for i in range(16)] == list(confirm_protocol.ARMS[1:]) * 4
    assert study.choose_slots([1, 5, 16]) == [0, 4, 15]
    for slots in ([], [0], [2, 1], [1, 1], [17]):
        with pytest.raises(ValueError):
            study.choose_slots(slots)
    r, e = fixture(4)
    r["roster"]["rows"][4].update(status="failed", reason="physical heat")
    for name in study.ARMS:
        a = study.trial_packet(r, e, 4, name)
        assert a == dict(unavailable="six_year_failed", reason="physical heat")


def test_actual_q_is_selected_without_clean_target_and_no_refit():
    r, e = fixture(2)
    assert study.trial_packet(r, None, 2, "base")["q"] == [1.0] * 4
    assert study.trial_packet(r, None, 2, "truth")["q"] == r["trials"]["sample"]["multipliers"]["mix3"]
    f = study.trial_packet(r, e, 2, "metric")
    assert f["tag"] == "mix3-noise1" and f["q"] == [0.99, 1.01, 0.97, 1.02]
    with pytest.raises(ValueError, match="wrong"):
        study.trial_packet(r, e, 2, "main")
    item = e["sites"]["sample"]["results"]["mix3-noise1"]
    item["noise"] = 0
    with pytest.raises(ValueError, match="target changed"):
        study.trial_packet(r, e, 2, "metric")
    item["noise"] = 1
    item["physical_parameters"][1] += 0.1
    with pytest.raises(AssertionError):
        study.trial_packet(r, e, 2, "metric")
    item.update(status="failed", reason="replay")
    assert study.trial_packet(r, e, 2, "metric") == dict(unavailable="inverse_failed", reason="replay")


def test_control_prefix_preserves_zeros_and_ignores_later_values():
    a = np.ones((study.N, 6))
    a[:3, 0] = 0.0
    ref = a[:2190].copy()
    a[2190:] *= 5
    assert study.prefix(a, ref)["zeros"] == 3
    a[0, 0] = 1e-14
    with pytest.raises(AssertionError):
        study.prefix(a, ref)
    a[0, 0] = 0.0
    a[2189, -1] += 2e-8
    with pytest.raises(AssertionError):
        study.prefix(a, ref)


def test_independent_seals_bind_status_input_and_packet(tmp_path):
    contract = dict(slot=3, receipt="input", packet=dict(q=[1.0, 1.0, 1.0, 1.0]))
    row = dict(complete=True, contract=contract, status="unavailable", reason="early snow")
    (tmp_path / "run.json").write_text(json.dumps(row))
    (tmp_path / "complete.json").write_text(json.dumps(dict(run=study.sha(tmp_path / "run.json"))))
    assert study.sealed(tmp_path, contract)[0] == row
    with pytest.raises(ValueError, match="changed"):
        study.sealed(tmp_path, {**contract, "slot": 5})
    (tmp_path / "run.json").write_text("{}")
    with pytest.raises((ValueError, AssertionError), match="SHA"):
        study.sealed(tmp_path, contract)


def test_hybrid_obtains_only_prepared_case_and_parameter_vector(tmp_path):
    case = SimpleNamespace(private_marker=object())
    params = np.array([55.0, 0.04, 0.2, 15.0])

    def predict(inputs, x):
        assert inputs is case and x is params
        end = np.array([1.0, 2.0])
        from collections import namedtuple

        col = namedtuple("Column", "clock state")(study.CLOCK[-1], end)
        return (
            col,
            dict(clock=study.CLOCK, obs=np.zeros((len(study.CLOCK), 6))),
            dict(samples=[{}], segments=16, closure={}),
        )

    out = study.public_hybrid(predict, tmp_path / "h", case, params)
    assert out["daily"] == study.sha(tmp_path / "h/daily.npz")
    assert out["final"] == study.sha(tmp_path / "h/final.npz")
