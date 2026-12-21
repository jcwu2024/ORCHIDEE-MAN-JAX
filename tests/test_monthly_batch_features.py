"""Quantitative checks of A2 and A5 aggregation with synthetic trajectories."""

from collections import Counter
from copy import deepcopy

import pytest

from research.monthly_coarse_graining import batch_features as features
from research.monthly_coarse_graining import batch_summary as summary


def example(carbon, auxiliary):
    return dict(years=6, parts=[carbon] * 5 + [auxiliary] * 10, loss=carbon + auxiliary, stats=[0] * 7 + [1.0e-11, 2])


def step(norm, *examples):
    return dict(norm=norm, examples=examples, cpu_s=3.5, wall_s=4.0)


def test_average_samples_but_count_clipping_per_update():
    items = [step(1.0, example(2, 3), example(1, 0)), step(1.1, example(3, 3))]
    values = features.epoch_values(items)
    assert (values["examples"], values["updates"], values["years"]) == (3, 2, 18)
    assert values["loss"] == 4 and values["carbon"] == 2 and values["auxiliary"] == 2
    assert values["clip_fraction"] == 0.5 and values["clipped"] == 1
    assert values["max_live"] == 1.0e-11 and values["negative"] == 6
    assert values["batch_cpu_s"] == 7 and values["batch_wall_s"] == 8
    items[0]["examples"][0]["loss"] *= 2
    with pytest.raises(AssertionError):
        features.epoch_values(items)


def curve(lo, hi):
    return [dict(epoch=i, loss=2 * i, carbon=i, auxiliary=i, clip_fraction=0) for i in range(lo, hi + 1)]


def test_first_ten_and_appended_five_have_separate_indices():
    before, more = curve(1, 10), curve(11, 15)
    r = features.change(before, more)
    assert r["loss_8_10"] == 18 and r["loss_13_15"] == 28
    assert r["loss_relative_pct"] == pytest.approx(100 * 10 / 18)
    assert r["clip_fraction_relative_pct"] is None
    with pytest.raises(ValueError):
        features.change(before, more[:-1])


def test_attempts_preserve_domains_denominators_and_clocks():
    dev = {"sites": {f"d{i}": {"strict": dict(status="physical_failed", reason="physics")} for i in range(8)}}
    long = {
        "sites": {
            f"l{i}": dict(
                role="main", status="model_failed", backends={"strict": dict(status="failed", reason="check")}
            )
            for i in range(10)
        }
    }
    good = dict(
        status="ok",
        closure=dict(live_gC=1e-13, npp_gC=2e-16),
        last_clock=140160,
        negative=[dict(gpp=-1e-5)],
        zero_days=6,
    )
    dev["sites"]["d0"]["strict"] = {
        "status": "model_failed",
        "arms": {
            a: good if a == "base" else dict(status="failed", reason="check") for a in features.window_assess.ARMS
        },
    }
    rows = features.attempts(dev, long, "strict")
    assert Counter(r["status"] for r in rows) == {"physical_failed": 21, "ok": 1, "failed": 12}
    assert rows[0]["negative_days"] == 1 and rows[0]["min_negative_gpp"] == -1e-5
    assert rows[1]["negative_days"] is None
    with pytest.raises(ValueError, match="clock"):
        features.attempt("long", "l1", "main", "base", good)
    bad = deepcopy(good)
    bad["closure"]["live_gC"] = 1e-8
    with pytest.raises(ValueError, match="carbon"):
        features.attempt("development", "d0", "validation", "base", bad)


def test_final_biomass_uses_absolute_error_and_no_additional_or_failed_station():
    item = dict(role="main", status="ok", site="a", AGB_error=-2, BGB_error=1)
    stock = [item, dict(item, site="b", role="additional"), dict(item, site="c", status="failed")]
    info = dict(by_site={"s": dict(A=0.1, B=0.2, D=0.3)}, future={"a": 0.01})
    result = features.metrics(info, stock)
    assert result["AGB"] == {"a": 2} and result["BGB"] == {"a": 1}
    assert result["D"] == {"s": 0.3} and result["T"] == {"a": 0.01}
    with pytest.raises(ValueError):
        features.metrics(info, stock[1:])


def test_annual_and_period_reconstruction_are_separate():
    stub = dict(first_year=1963, last_year=1963, days=365)
    ref = dict.fromkeys(features.OBS, 42.0)
    yearly = [dict(stub, first_year=i, last_year=i, physical=ref, predicted=ref) for i in range(1963, 2011)]
    periods = {"annual": yearly}
    for name, (lo, hi) in features.window_long.WINDOWS.items():
        periods[name] = dict(
            first_year=lo,
            last_year=hi,
            T=0,
            components=dict.fromkeys(features.OBS, 0.0),
            scale=ref,
            raw_rmse=ref,
            daily_rmse=ref,
            physical=ref,
            predicted=ref,
            error=ref,
        )
    sample = {"sites": {"a": {"role": "main", "backends": {"strict": dict(status="ok", periods=periods)}}}}
    assert len(features.temporal(sample, "strict")) == 24
    years = features.annual(sample, "strict")
    assert len(years) == 48 and years[-1]["year"] == 2010 and years[-1]["BGB_physical"] == 42
    yearly[3]["days"] -= 1
    with pytest.raises(ValueError):
        features.annual(sample, "strict")


def test_previous_scores_include_failures_and_cannot_be_replaced():
    fields = summary.PUBLISHED_FIELDS
    actual = dict.fromkeys(fields, 1)
    old = dict.fromkeys(fields, "1")
    actual["D_site"] = actual["T_site"] = "1"
    actual["AGB_mae"] = None
    old["AGB_mae"] = ""
    summary.match_published(actual, old)
    with pytest.raises(ValueError, match="missing"):
        summary.match_published(dict(actual, AGB_mae=0), old)
    with pytest.raises(ValueError, match="changed"):
        summary.match_published(dict(actual, moved_at_base=2), old)
