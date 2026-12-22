"""Yearly trends are paired on the same strict sites as the C1 late-period summary."""

import pytest

from research.monthly_coarse_graining import bridge_scale_figure as figure


def test_yearly_errors_are_site_weighted_on_complete_pairs():
    samples = [
        dict(site=s, year=str(y), backend=b, ref_AGB="10", model_AGB=x)
        for s, x in (("one", "11"), ("two", "7"), ("excluded", "50"))
        for b in ("strict", "signed")
        for y in range(1963, 2011)
    ]
    assert figure.annual_errors(samples, ["one", "two"], "AGB") == [(y, 2.0) for y in range(1963, 2011)]
    with pytest.raises(ValueError, match="48 years"):
        figure.annual_errors(samples[1:], ["one", "two"], "AGB")
    with pytest.raises(ValueError, match="duplicate"):
        figure.annual_errors(samples + samples[:1], ["one", "two"], "AGB")


def test_annotation_uses_the_exact_paired_difference():
    tables = dict(coverage=[], scores=[], pairs=[])
    dev = {}
    for i, m in enumerate(figure.MODELS):
        dev[m] = [
            dict(
                site=s,
                year=str(y),
                backend="strict",
                ref_AGB="1",
                model_AGB=str(i + 2),
                ref_BGB="0",
                model_BGB=str(i + 1),
            )
            for y in range(1963, 2011)
            for s in ("a", "b")
        ]
        for g in figure.GROUPS:
            header = dict(group=g, backend="strict")
            tables["coverage"].append(dict(**header, model=m, planned="3", common="2", common_sites="a b"))
            for v in figure.STOCKS:
                tables["scores"].append(dict(**header, model=m, variable=v, scope="common", n="2", mae=str(i + 1)))
                if i:
                    tables["pairs"].append(
                        dict(
                            **header,
                            baseline=figure.MODELS[0],
                            candidate=m,
                            variable=v,
                            metric="mae",
                            before="1",
                            after=str(i + 1),
                            change=str(i),
                            omit_min=str(i - 1),
                            omit_max=str(i + 1),
                        )
                    )
    rows = figure.extract(tables, dev)
    assert len(rows) == 5 * 4 * 2 + 4 * 48 * 2
    assert rows[0][:3] == ("old8", 3, "a b")
    tables["pairs"][0]["change"] = "-1"
    with pytest.raises(AssertionError):
        figure.extract(tables, dev)
