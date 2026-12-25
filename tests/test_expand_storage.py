"""Synthetic D6 audits; all test arrays and identifiers are local fixtures."""

from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import expand_ledger, expand_store
from research.monthly_coarse_graining import multisoil_archive as tree
from research.monthly_coarse_graining import multisoil_bundle as bundle
from research.monthly_coarse_graining import multisoil_stage_cache as loader


def test_d6_only_the_requested_receipt(tmp_path, monkeypatch):
    site = "297.0-089.0"
    root = tmp_path / "src"
    batch = tmp_path / "packed"
    monkeypatch.setattr(loader.common, "scope", lambda x: 7 if x == site else pytest.fail("unselected site"))
    monkeypatch.setattr(loader.common, "CAMPAIGN", "expand_837c9fb5")
    folder = root / site / "cache-01"
    folder.mkdir(parents=True)
    for file in loader.selection(["base"], 2010) - loader.META:
        (folder / file).write_bytes(b"array")
    record = dict(site=site, stage="cache", format=loader.cache.codec.FORMAT, arms={"base": {}})
    tree.write(folder / "run.json", record)
    receipt = tree.stream_file(folder / "run.json")[1]
    tree.write(folder / "complete.json", dict(report=receipt))
    monkeypatch.setattr(loader.common, "verified", lambda where, s, kind, h: (tree.read(where / "run.json"), h))
    pin, _ = bundle.pack(root, batch, [site], ["cache-01"], 0)
    view = tmp_path / "view"
    with pytest.raises(ValueError, match="matching D6"):
        loader.stage(batch, pin, site, "0" * 64, ["base"], 1995, view, 0)
    assert not view.exists()
    digest, row = loader.stage(batch, pin, site, receipt, ["base"], 1995, view, 0)
    assert row["files"] == 5 and not (view / "base-2010.npz").exists()
    with pytest.raises(ValueError, match="wrong training view"):
        loader.load(view, site, "base", 2010, digest)
    with pytest.raises(ValueError, match="wrong training view"):
        loader.load(view, site, "alloc_min_minus", 1995, digest)


def test_refuse_unpinned_or_unrelated_stages(tmp_path, monkeypatch):
    monkeypatch.setattr(expand_store.common, "CAMPAIGN", expand_store.plan.NAME)
    monkeypatch.setattr(expand_store.common, "scope", lambda x: 7)
    for tag in (["cache-01"], ["native-01", "native-02"], ["../native-01"], ["input-01", "cache-01"]):
        with pytest.raises(ValueError):
            expand_store.targets(SimpleNamespace(site="297.0-089.0", stage=tag), tmp_path)


def test_ledger_needs_time_order_and_preserves_failure():
    data = {}
    for i in range(10):
        row = dict(
            first_clock=i * 87600 + 48,
            last_clock=(i + 1) * 87600,
            days=1825,
            full_demand=True,
            closed=True,
            minimum_gpp=0.0,
            minimum_root_gC=0.0,
            max_abs={"root": 1e-12},
        )
        for name in ("negative_gpp", "negative_root", "root_floor", "reserve_floor", "invalid"):
            row[name] = dict(days=0, first_clock=None)
        for name in (
            "negative_root_gC",
            "root_credit_gC",
            "reserve_credit_gC",
            "negative_day_reserve_debit_gC",
            "negative_day_credit_gC",
            "negative_half_hours",
        ):
            row[name] = 0.0
        data[i] = row
    data[4]["negative_root"] = dict(days=1, first_clock=4 * 87600 + 96)
    assert expand_ledger.merge(data)["first"]["negative_root"] == 4 * 87600 + 96
    assert expand_ledger.merge(data)["passed"]
    data[6]["invalid"]["days"] = 1
    assert not expand_ledger.merge(data)["passed"]
    data[4]["first_clock"] += 48
    with pytest.raises(ValueError, match="clock"):
        expand_ledger.merge(data)
