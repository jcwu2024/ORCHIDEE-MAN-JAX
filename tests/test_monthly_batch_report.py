"""Unit fixtures for complete-case descriptive reductions of repeated experiments."""

import pytest

from research.monthly_coarse_graining import batch_report as report


def test_effects_exclude_incomplete_sites_but_keep_failures_in_the_denominator():
    v = dict(
        expected="8",
        n="8",
        delta_mean="-1",
        relative_pct="-50",
        before_mean="2",
        after_mean="1",
        improved="6",
        unstable="False",
        dev_complete="True",
        dev_eligible="False",
        time_complete="True",
        time_eligible="True",
        joint_eligible="False",
    )
    fewer = dict(v, n="7", after_mean="0.1", time_complete="False", time_eligible="False")
    result = report.effects({"a": {"T": v}, "b": {"T": fewer}}, "T")
    assert result["planned"] == 2 and result["complete"] == result["time_pass"] == 1
    assert result["after"] == 1 and result["median_pct"] == -50
    only = report.effects({"a": {"T": fewer}}, "T")
    assert only["median_pct"] is None and only["after"] is None


def test_components_reproduce_the_full_scores_and_keep_the_base_separate():
    header = dict(task="expanded", mode="extended", backend="strict")
    pairs = {
        ("m96", "43"): {
            "A": dict(n="7", before_mean="2", after_mean="2"),
            "B": dict(n="7", before_mean="1", after_mean="1"),
            "D": dict(n="7", before_mean="4", after_mean="4"),
            "T": dict(n="6"),
        }
    }
    base = [
        dict(metric=label, arm=arm, channel=c, value=str(value))
        for c in report.source.extract.OBS
        for _ in range(7)
        for label, arm, value in (("A", "base", 1), ("A", "lo", 2), ("A", "hi", 3), ("D", "lo", 4), ("D", "hi", 4))
    ]
    models = {("m96", "expanded", "43", mode, "strict"): {"forecast": base} for mode in ("short", "extended")}
    data = list(report.channels(models, header, pairs))
    assert len(data) == 24 and data[-1]["after"] is None
    assert {r["metric"]: r["before"] for r in data} == dict(A=2, B=1, D=4, T=None)
    base.pop()
    with pytest.raises(ValueError, match="missing component"):
        list(report.channels(models, header, pairs))


def test_fixed_panel_keeps_opposite_bias_and_the_additional_site_separate():
    header = dict(task="core29", mode="more", backend="signed")
    pairs = {
        ("m48", "17"): {
            "T": dict(n="8"),
            "AGB": dict(before_mean="1", after_mean="2"),
            "BGB": dict(before_mean="1", after_mean="2"),
        }
    }
    by_model = {}
    for mode, sign in (("short", 1), ("more", -2)):
        rows = [
            dict(
                site=s,
                role="main",
                year=str(y),
                AGB_physical="40",
                BGB_physical="20",
                AGB_predicted=str(40 + sign),
                BGB_predicted=str(20 - sign),
            )
            for s in report.source.window_long.MAIN
            for y in range(1963, 2011)
        ]
        by_model["m48", "core29", "17", mode, "signed"] = {"annual": rows}
    scores = list(report.stocks(by_model, header, pairs))
    assert len(scores) == 192 and scores[47]["after_bias"] == -2 and scores[47]["after_mae"] == 2
    assert scores[95]["after_bias"] == 2
    assert scores[-1]["complete"] == 0 and scores[-1]["before_mae"] is None
    rows.pop()
    with pytest.raises(ValueError, match="annual panel"):
        list(report.stocks(by_model, header, pairs))


def test_repeated_trials_are_kept_separate_from_the_discovery_seed():
    rows = []
    for family in report.source.compare.FAMILIES:
        for seed in ("17", "43", "71"):
            for metric in report.source.compare.METRICS:
                rows.append(
                    dict(
                        family=family,
                        seed=seed,
                        metric=metric,
                        task="expanded",
                        candidate_mode="extended",
                        reference_mode="short",
                        aggregation="seed",
                        backend="signed",
                        evidence="prior" if seed == "17" else "new",
                        n="7",
                    )
                )
    header, comparisons = report.cases(rows, report.STRATA[-1], "signed")
    assert len(comparisons) == 8 and {k[1] for k in comparisons} == {"43", "71"}
    selected = []
    for family, seed in comparisons:
        for band, n in (("all7", 7), ("163", 1), ("321", 1), ("other5", 5)):
            for truth, scale in (("base", 1), ("changed", 2)):
                for method in ("own", "shared"):
                    selected.append(
                        dict(
                            **header,
                            family=family,
                            seed=seed,
                            band=band,
                            truth=truth,
                            method=method,
                            common=str(n * scale),
                        )
                    )
    counts = list(report.transfers(selected, header, comparisons))
    assert len(counts) == 16 and counts[0]["common"] == 56
    selected[0]["common"] = "6"
    with pytest.raises(ValueError, match="coverage"):
        list(report.transfers(selected, header, comparisons))
    rows.pop()
    with pytest.raises(ValueError, match="comparison group"):
        report.cases(rows, report.STRATA[-1], "signed")
