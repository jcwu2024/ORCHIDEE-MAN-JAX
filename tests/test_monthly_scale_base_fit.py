"""Balanced samples, independent normalizers and scope guards for the existing network."""

from collections import Counter

import pytest

from research.monthly_coarse_graining import scale_base_fit as s


@pytest.mark.parametrize("task", s.TASKS)
def test_exposure_and_steps(task):
    n = s.TASKS[task][0]
    sites = [str(i) for i in range(n)]
    expected = {"10A": 250, "10B": 250, "expanded": 1450, "matched": 730}.get(task, 350)
    for mode, factor in (("pre", 2), ("short", 1)):
        steps = s.schedule(sites, task, mode)
        assert len(steps) == expected * factor
        assert len([i for i in range(len(steps) + 1) if s.keep(i, steps)]) == 4 + steps[-1][0]
        assert Counter(key for _, keys in steps for key in keys) == Counter(
            {(site, arm): steps[-1][0] for site in sites for arm in s.catalog.ARMS}
        )
    if task == "expanded":
        assert steps == s.schedule(sites, task, "extended")
    else:
        with pytest.raises(ValueError):
            s.schedule(sites, task, "extended")


@pytest.mark.parametrize("mode", ["pre", "short"])
def test_equal_budget_changes_batch_boundaries_only(mode):
    stations = [str(i) for i in range(58)]
    matched = s.schedule(stations, "matched", mode)
    full = s.schedule(stations, "expanded", mode)
    assert matched[:72] == full[:72] and len(matched[72][1]) == 1 and len(full[72][1]) == 2
    assert [k for _, keys in matched for k in keys] == [k for _, keys in full[: len(full) // 2] for k in keys]
    singletons = [(i, e) for i, (e, keys) in enumerate(matched, 1) if len(keys) == 1]
    assert [i for i, _ in singletons] == list(range(73, len(matched) + 1, 73))


def test_normalization_is_scoped_to_requested_six_year_data(monkeypatch):
    names = list("abc")
    roster = {k: {"site": k} for k in names}
    inputs = ({"expanded": names}, {(k, y): ("dummy", None, None, roster[k]) for k in names for y in (6, 24)}, {})
    spec = dict(roster={"rows": [roster["b"], roster["a"]]}, contract={"years": {"a": 24, "b": 6}})
    ds = s.Subset(spec, inputs, None)
    assert list(ds.rows) == ["b", "a"] and set(ds.paths) == {("a", 24), ("a", 6), ("b", 6)}
    with pytest.raises(ValueError):
        ds.case("c", 6)
    with pytest.raises(ValueError):
        ds.case("b", 24)
    monkeypatch.setattr(ds, "read", lambda site, arm, years: (None, (site, arm, years), None))
    assert list(ds.normalization_samples()) == [(site, arm, 6) for site in ("b", "a") for arm in s.catalog.ARMS]


def test_checked_counts_and_loss():
    x = dict(key=["a", "vc90"], loss=1.0, parts=[1.0] * 10, stats=[0, 200], years=6)

    def check(**changes):
        s.validate_example(dict(x, **changes), ("a", "vc90"), dict(mode="pre"))

    check()
    for bad in (
        dict(stats=[0, 2190 * 11 + 1]),
        dict(loss=2.0),
        dict(years=24),
        dict(key=["b", "base"]),
        dict(parts=[1.0] * 9),
    ):
        with pytest.raises(ValueError):
            check(**bad)
