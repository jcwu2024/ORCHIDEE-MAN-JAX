"""Synthetic D12 metadata and zero-based annual error series only."""

import json

import pytest

from research.monthly_coarse_graining import succession_score as score


@pytest.fixture(autouse=True)
def _synthetic_errors(monkeypatch):
    # Feed precomputed synthetic scores only. The remote entry delegates to D10 forge_score.errors.
    def errors(reference, estimates):
        assert reference == "zero"
        return estimates

    monkeypatch.setattr(score, "_errors", errors)


def _scores(gain):
    result = dict.fromkeys(score.FIELDS, abs(gain))
    result.update(net5_mae_AGB=abs(gain) / 46, net5_bias_BGB=-gain / 46, mae_AGB=abs(gain) / 50, end_bias_BGB=-gain)
    return result


def _row(gain):
    models = {}
    for arm in score.ARMS:
        for stage in score.STAGES:
            models[arm + "-" + stage] = {
                mode: dict(annual=_scores(0), negative_days=0) for mode in ("strict", "signed")
            }
    models[score.CONTROL] = {mode: dict(annual=_scores(gain), negative_days=0) for mode in ("strict", "signed")}
    return dict(soil=2, block=(0, 0), compact=dict(annual="zero"), native=dict(annual="zero"), models=models)


def _select(records, **fields):
    (match,) = [r for r in records if all(r[k] == v for k, v in fields.items())]
    return match


def test_control_influence_and_fixed_curve():
    rows = {"z": _row(10), score.WATCH: _row(8), "a": _row(0)}
    rows["a"]["models"]["m96-S"]["strict"] = dict(reason="dry", first=7)
    rows["z"]["native"] = dict(reason="unavailable")
    panels, files = score.tables(rows)
    json.dumps((panels, files), allow_nan=False)
    assert panels["history/compact/strict"]["common"] == ["261.0-097.0", "a", "z"]
    assert panels["history-cross/compact/strict"]["common"] == [score.WATCH, "a"]
    assert panels["own-cross/m96-S/compact/strict"]["common"] == [score.WATCH]
    assert panels["own-cross/intraday-S/compact/strict"]["common"] == [score.WATCH, "a"]
    for group, stage in (("D11", "F1"), ("F2", "F2"), ("F3", "F3")):
        key = dict(scope=group + "-cross", before=score.CONTROL, after="intraday-" + stage, metric="late_net_abs_AGB")
        for ref in ("compact", "native"):
            diff = _select(files["changes"], **key, mode="strict", reference=ref)
            assert diff["common"] == 2 and diff["delta"] == -4
    assert panels["all/compact/strict"]["common"] == [score.WATCH, "z"]
    assert panels["all/compact/signed"]["common"] == [score.WATCH, "a", "z"]
    assert files["failures"] == [dict(site="a", mode="strict", model="m96-S", reason="dry", clock=7)]
    key = dict(scope="D11", reference="compact", mode="strict")
    change = _select(files["changes"], **key, before=score.CONTROL, after="intraday-F1", metric="late_net_abs_AGB")
    assert (change["improved"], change["worse"], change["tied"]) == (2, 0, 1)
    assert (change["delta"], change["median"]) == (-6, -8)
    assert change["top_site"] == "a" and change["drop_top_delta"] == -9
    assert change["drop_min_delta"] == -9 and change["drop_max_delta"] == -4
    assert change["share261"] == pytest.approx(8 / 18)
    assert change["drop261_delta"] == -5
    stats = _select(files["metrics"], **key, model=score.CONTROL)
    assert stats["net5_mae_AGB"] == pytest.approx(6 / 46)
    assert stats["net5_bias_BGB"] == pytest.approx(-6 / 46)
    assert stats["mae_AGB"] == pytest.approx(6 / 50)
    assert stats["median_end_bias_BGB"] == -8


def test_partial_release_and_zero_denominator():
    rows = {"a": _row(2)}
    del rows["a"]["models"]["m96-F3"]
    rows["a"]["models"]["m96-F2"]["strict"] = dict(reason="clock")
    panels, files = score.tables(rows)
    json.dumps((panels, files), allow_nan=False)
    assert "history/compact/strict" not in panels and "curve-intraday/compact/strict" in panels
    key = dict(scope="pair", reference="compact", mode="strict", before="m96-F1", after="m96-F2")
    point = _select(files["metrics"], **key, model="m96-F1")
    assert (point["total"], point["success"], point["paired"], point["common"]) == (1, 1, 1, 0)
    assert point["mae_BGB"] is None
    change = _select(files["changes"], **key, metric="mae_BGB")
    assert change["delta"] is None and change["top_site"] is None
    single = _select(files["changes"], **{**key, "mode": "signed"}, metric="mae_BGB")
    assert single["delta"] == 0 and single["drop_top_delta"] is None
    with pytest.raises(ValueError, match="incomplete"):
        score.tables({**rows, "z": _row(1)})
