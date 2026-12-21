"""Separation of entry bias, change error and missing predictions."""

import csv
from itertools import product

import pytest

from research.monthly_coarse_graining import batch_growth as g


def test_offset_and_growth_use_different_origins():
    series = {y: (3 * y, 3 * y + 7) for y in g.YEARS}
    assert g.errors(series) == dict(
        start_error=7,
        end_error=7,
        net_error=0,
        annual_change_mae=0,
        physical_stock=3 * 1998.5,
        stock_mae=7,
        physical_net=72,
        physical_annual_abs=3,
    )
    series[1987] = (3 * 1987, 3 * 1987 + 10)
    stats = g.errors(series)
    assert stats["net_error"] == 0 and stats["annual_change_mae"] == 6 / 24
    series[1986] = (3 * 1986, 3 * 1986 + 8)
    stats = g.errors(series)
    assert stats["net_error"] == -1 and stats["annual_change_mae"] == 5 / 24
    del series[1963]
    with pytest.raises(ValueError, match="incomplete years"):
        g.errors(series)


def fixture():
    roster = [str(k) for k in range(8)]
    annual, ends = [], []
    for b, f, s, m, i in product(g.ENTRIES, g.FAMILIES, g.SEEDS, g.MODES, roster):
        tag = dict(backend=b, task="expanded", role="main", family=f, seed=s, mode=m, site=i)
        fail = (b, f, s, m, i) == ("strict", "m48", "43", "short", "0")
        ends.append(dict(**tag, status="failed" if fail else "ok", AGB_error=1, BGB_error=-2))
        if not fail:
            annual.extend(
                dict(**tag, year=y, AGB_physical=y, AGB_predicted=y + 1, BGB_physical=y / 2, BGB_predicted=y / 2 - 2)
                for y in g.YEARS
            )
    return annual, ends, roster


def test_failure_excludes_only_the_registered_group(tmp_path):
    rows = g.reduce_growth(*fixture())
    assert len(rows) == 2 * 4 * 2 * 3 * 8 * 2
    assert sum(not r["site_matched"] for r in rows) == 3 * 2
    assert sum(not r["panel_complete"] for r in rows) == 3 * 2 * 8
    assert all(r["site_matched"] for r in rows if r["backend"] == "signed")
    assert sum("end_error" not in r for r in rows) == 2
    path = tmp_path / "growth.tsv"
    g.save(rows, "original", path)
    with path.open(encoding="utf8") as f:
        r = next(csv.DictReader(f, delimiter="\t"))
    assert r["end_error"] == "" and r["summary_sha256"] == "original" and r["status"] == "failed"
    with pytest.raises(FileExistsError):
        g.save(rows, "other", path)


def test_changed_source_rejected():
    annual, ends, main = fixture()
    with pytest.raises(ValueError, match="endpoint mismatch"):
        g.reduce_growth(annual, [ends[0], dict(ends[1], BGB_error=0), *ends[2:]], main)
    with pytest.raises(ValueError, match="different physical"):
        g.reduce_growth([dict(annual[0], AGB_physical=1), *annual[1:]], ends, main)
    with pytest.raises(ValueError, match="duplicate year"):
        g.reduce_growth([*annual, annual[0]], ends, main)
    with pytest.raises(ValueError, match="incomplete grid"):
        g.reduce_growth(annual, ends[1:], main)
