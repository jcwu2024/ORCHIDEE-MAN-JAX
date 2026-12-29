"""Fixed-site inference checks on small invented rows (no simulation)."""

from research.monthly_coarse_graining import replicate_ecology as eco
from research.monthly_coarse_graining import replicate_tables as tables


def test_registered_decision_uses_all_four_and_stability():
    def endpoint(x, n=63):
        return dict(zip(tables.FOCUS, x, strict=True), success=n)

    values = {3: endpoint([10, 10, 10, 10]), 4: endpoint([9, 9, 9, 9]), 5: endpoint([8, 8, 8, 9.1])}
    assert tables.continue_rule(values)["suggest_more"]
    for point in (
        endpoint([8, 8, 8, 9.21]),
        endpoint([8, 8, 8, 8], 62),
        endpoint([8, 8, 9, 9]),
        endpoint([7, 7, 7, 10]),
    ):
        assert not tables.continue_rule(values | {5: point})["suggest_more"]


def test_distinguish_own_pair_fixed_and_both():
    names = {f"s{n}-{a}-F{i}" for n in tables.SEEDS for a in tables.ARMS for i in range(1, 6 if n == 43 else 4)}
    scopes = list(tables.cohorts(names))
    assert {label: len(x) for label, x in scopes if label != "pair"} == {"long43": 10, "initF3": 6, "initCurve": 18}
    for scope, group in scopes:
        assert set(group) <= names
        for old, new in tables.contrasts(scope, group):
            assert old != new and {old, new} <= set(group)
    ids = [tuple(x) for k, x in scopes if k == "pair"]
    assert len(ids) == len(set(ids)) and ("s43-m96-F3", "s43-m96-F5") in ids


def test_influential_site_changes_both_growth_votes():
    sites = ["a", "b", "c"]
    values = {}
    for seed in tables.SEEDS:
        values[f"s{seed}-m96-F3"] = {s: dict.fromkeys(tables.LATE, 2.0) for s in sites}
        values[f"s{seed}-intraday-F3"] = {
            s: dict.fromkeys(tables.LATE, v)
            for s, v in zip(sites, ([0.5, 2.1, 2.1] if seed != 71 else [3, 3, 3]), strict=True)
        }
    votes = tables.sign_counts(sites, values)
    assert votes["all"] == [43, 17] and not votes["a"] and votes["c"] == [43, 17]
    for arm, value in (("m96", 1), ("intraday", 5)):
        values[f"s17-{arm}-F3"]["d"] = dict.fromkeys(tables.LATE, value)
    local = tables.sign_counts(None, values)
    assert local["all"] == [43] and local["d"] == [43, 17]
    assert tables.sign_counts(sites, values) == votes


def test_attention_requires_two_same_seeds_and_not_one_site():
    def support(fixed, paired, dropped):
        tab = dict(
            metrics=[],
            changes=[
                dict(
                    scope="pair",
                    both=0,
                    reference="compact",
                    mode="strict",
                    metric=k,
                    before=f"s{seed}-m96-F3",
                    after=f"s{seed}-intraday-F3",
                    delta=-1.0 if seed in paired else 1.0,
                )
                for seed in tables.SEEDS
                for k in tables.LATE
            ],
        )
        return tables.decisions(
            tab,
            {
                "compact/strict/own/initF3": dict(all=fixed, a=dropped),
                "compact/strict/own/initF3_pair": dict(all=paired, a=paired),
            },
        )["attention"]

    assert support([43, 17], [43, 17], [43, 17])["repeatable"]
    assert not support([43, 17], [43, 71], [43, 17])["repeatable"]
    assert not support([43, 17], [43, 17], [43])["repeatable"]


def test_climate_bins_scale_and_single_site():
    assert [eco.classify(x, (1, 2)) for x in (1, 2, 3)] == ["low", "middle", "high"]
    rows = {"x": (3, -1, -4), "y": (1, 1, 0)}
    r = eco.describe(rows)
    assert (r["bias"], r["mae"], r["absolute_ratio"], r["under"]) == (0, 2, 1, 1)
    assert (r["largest"], r["largest_share"], r["without_largest"]) == ("x", 0.75, 1.0)
    v = eco.describe({"x": (0, 0, 0)})
    assert v["absolute_ratio"] is None and v["without_largest"] is None
    assert eco.describe({}) == {}
