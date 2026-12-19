"""Frozen-panel admission, stat caching and exact archive-control tests."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import archive_panel as panel


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf8")
    return panel.file_sha(path)


def make_selection(path):
    ids = [f"{i:03d}.0-111.0" for i in range(1, 57)]
    groups = {}
    sites = []
    offset = 0
    for group, n in panel.GROUPS.items():
        groups[group] = ids[offset : offset + n]
        sites.extend({"site": site, "group": group} for site in groups[group])
        offset += n
    record = dict(seed=20261219, groups=groups, sites=sites)
    put(path, record)
    return record


def test_selection_is_fixed_order_and_disjoint(tmp_path):
    p = tmp_path / "selection.json"
    rec = make_selection(p)
    rows, digest = panel.selection(p)
    assert [group for _, group in rows[:32]] == ["train"] * 32
    assert rows[32][1] == "validation" and rows[40][1] == "test"
    assert digest == panel.file_sha(p)
    rec["groups"]["test"][0] = rec["groups"]["train"][0]
    put(p, rec)
    with pytest.raises(ValueError, match="overlapping spatial groups"):
        panel.selection(p)


def test_selection_rejects_wrong_record_order(tmp_path):
    p = tmp_path / "selection.json"
    rec = make_selection(p)
    rec["sites"][0], rec["sites"][1] = rec["sites"][1], rec["sites"][0]
    put(p, rec)
    with pytest.raises(ValueError, match="selection record ordering"):
        panel.selection(p)


def test_forcing_hash_cache_detects_file_changes(tmp_path):
    p = tmp_path / "file.nc"
    p.write_bytes(b"forcing")
    receipt = panel.stable_file(p)
    assert panel.stable_file(p, receipt) == receipt
    p.write_bytes(b"forcing2")
    with pytest.raises(ValueError, match="signature changed"):
        panel.stable_file(p, receipt)


def test_forcing_cache_includes_each_year_and_does_not_rehash(tmp_path, monkeypatch):
    root = tmp_path / "root"
    cache = tmp_path / "receipts"
    cache.mkdir()
    forcing = root / "data/forcing"
    forcing.mkdir(parents=True)
    (root / "configs").mkdir()
    for year in panel.YEARS:
        (forcing / f"cruncep_twodeg_{year}.nc").write_bytes(f"forcing{year}".encode())
    (root / "configs/orchidee_man_250919.yaml").write_bytes(b"config")
    r = panel.forcing_receipts(root, cache)
    assert set(r["years"]) == {str(y) for y in panel.YEARS}

    def block(_):
        raise AssertionError("unexpected repeated streamed hash")

    monkeypatch.setattr(panel, "file_sha", block)
    assert panel.forcing_receipts(root, cache) == r
    (forcing / "cruncep_twodeg_1964.nc").write_bytes(b"changed")
    with pytest.raises(ValueError, match="signature changed"):
        panel.forcing_receipts(root, cache)


def test_verify_first_forcing_reconstructs_static_48_rows():
    data = {k: np.ones((2, 48)) * 2 for k in panel.FIRST_FIELDS}
    data["salinity"] = np.ones(1)
    data["tide_height"] = np.ones((1, 584))
    expected = {
        k: panel.array_sha(np.repeat(data[k][None], 48, axis=0) if k in ("salinity", "tide_height") else data[k][0])
        for k in panel.FIRST_FIELDS
    }
    years = [{"year": 1963, "days": 2, "first_forcing": expected}]
    panel.verify_first_fields(data, years)
    data["temp_air"][0, 0] += 1e-10
    with pytest.raises(ValueError, match="temp_air"):
        panel.verify_first_fields(data, years)


def test_bundle_selection_and_clock_are_required():
    site = "109.0-103.0"
    manifest = dict(
        format=1,
        name="control",
        mode="control",
        site_code=site,
        panel_selection="s",
        start=dict(site=site, year=1963, initial_clock=35040, forcing_sha256="f"),
        config="c",
        history={"source_sha256": "old"},
    )
    forcing = dict(years={"1963": {"sha256": "f"}}, config={"sha256": "c"})
    panel.confirm_bundle(manifest, site, "s", forcing)
    manifest["site_code"] = "109"
    with pytest.raises(ValueError, match="full-site bundle identifier"):
        panel.confirm_bundle(manifest, site, "s", forcing)
    manifest["site_code"] = site
    manifest["start"]["initial_clock"] = 0
    with pytest.raises(ValueError, match="checkpoint date"):
        panel.confirm_bundle(manifest, site, "s", forcing)


def test_public_control_numeric_comparison_detects_single_changed_value():
    x = {"h": np.array([1.0, 2.0]), "clock": np.array([48, 96])}
    assert panel.compare_fields(x, x, "weather") == 2
    y = {k: v.copy() for k, v in x.items()}
    y["h"][0] += 1.0e-12
    with pytest.raises(AssertionError, match="weather:h"):
        panel.compare_fields(x, y, "weather")
    y["h"] = x["h"].astype(np.float32)
    with pytest.raises(ValueError, match="shape/dtype"):
        panel.compare_fields(x, y, "weather")
