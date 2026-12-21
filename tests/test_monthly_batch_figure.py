import pytest

from research.monthly_coarse_graining import batch_figure as fig


def test_common_site_changes_remain_marked_when_incomplete():
    rows = [
        dict(
            family=f,
            seed=str(s),
            candidate_mode=m,
            reference_mode="short",
            metric=k,
            aggregation="seed",
            n="6" if k == "D" else "8",
            expected="7" if k == "D" else "8",
            before_mean="5",
            after_mean="2",
            relative_pct="-60",
            delta_mean="-3",
            evidence="prior" if s == 17 and m == "extended" else "new",
        )
        for f in fig.FAMILIES
        for s in fig.SEEDS
        for m in fig.BATCH[1:]
        for k in fig.PANELS
    ]
    cells = fig.effects(rows)
    assert len(cells) == 96 and cells[0][6:9] == (-60.0, 8, 8)
    assert cells[1][6:9] == (-60.0, 6, 7) and cells[2][6] == -3.0
    assert cells[4][-1] == "prior"
    with pytest.raises(ValueError, match="matrix"):
        fig.effects(rows[:-1])
    rows[2]["delta_mean"] = "-60"
    with pytest.raises(ValueError, match="paired change"):
        fig.effects(rows)


def test_yearly_errors_exclude_all_methods_if_one_is_incomplete():
    stations = tuple("abcdefgh")
    data = [
        dict(
            site=site,
            family="m48",
            seed=str(seed),
            mode=mode,
            role="main",
            year=str(year),
            AGB_physical="10",
            AGB_predicted="12" if site < "e" else "8",
            BGB_physical="5",
            BGB_predicted="6",
        )
        for seed in (43, 71)
        for mode in fig.BATCH
        for site in stations
        for year in fig.YEARS
    ]
    data.pop()
    result = fig.tracks(data, stations)
    assert len(result) == 8 * 3 * 48 * 2
    assert {(r[0], r[1]) for r in result if r[5]} == {("m48", 43)}
    assert result[0][-2:] == (0, 2)
    assert all(r[6] is None and r[7] is None for r in result if not r[5])
    data[0]["AGB_physical"] = "11"
    with pytest.raises(ValueError, match="biomass controls"):
        fig.tracks(data, stations)
