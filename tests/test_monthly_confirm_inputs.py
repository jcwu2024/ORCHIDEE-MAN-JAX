import copy
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import archive_panel, compact_archive
from research.monthly_coarse_graining import confirm_inputs as inputs
from research.monthly_coarse_graining.compact_audit import AuditError, read_json, sha
from research.monthly_coarse_graining.fit_horizon import write


def plan():
    sites = [f"{5 + 20 * i:03d}.0-095.0" for i in range(16)]
    rows = [
        dict(
            site=site,
            group="confirm",
            block=list(compact_archive.block(site)),
            coordinate=list(compact_archive.coordinate(site)),
            static={"failures": []},
            origin=dict(
                archive="archive",
                archive_sha256="archive-sha",
                archive_bytes=50,
                receipt="receipt",
                receipt_sha256="receipt-sha",
                batch=1,
                checkpoint=None,
            ),
        )
        for site in sites
    ]
    return dict(groups={"confirm": sites}, sites=rows)


def test_frozen_confirmation_roster_requires_exact_order_and_blocks():
    value = plan()
    assert inputs.ordered_rows(value) == value["sites"]
    changed = copy.deepcopy(value)
    changed["sites"] = changed["sites"][::-1]
    with pytest.raises(ValueError, match="frozen order"):
        inputs.ordered_rows(changed)
    changed = copy.deepcopy(value)
    changed["sites"][0]["block"] = [0, 0]
    with pytest.raises(ValueError, match="selected geography"):
        inputs.ordered_rows(changed)
    changed = copy.deepcopy(value)
    changed["sites"][0]["static"]["failures"] = ["outside physical scope"]
    with pytest.raises(ValueError, match="static eligibility"):
        inputs.ordered_rows(changed)


def prepare_synthetic_panel(panel):
    for folder in ("bundle-receipts", "receipts", "bundles", "archive", "cases", "weather"):
        (panel / folder).mkdir()
    value = plan()
    write(panel / "selection.json", value)
    selection = sha(panel / "selection.json")
    start = dict(
        selection=selection, source={"confirm_inputs": "synthetic"}, forcing="synthetic-forcing", cpu_s=1.0, wall_s=2.0
    )
    write(panel / "inputs-start.json", start)
    return value["sites"], selection, start


def test_interrupted_bundle_is_terminal_and_never_restarted(tmp_path):
    rows, selection, start = prepare_synthetic_panel(tmp_path)
    row = rows[0]
    site = row["site"]
    partial = tmp_path / "archive" / site
    partial.mkdir()
    (partial / "partial-byte").write_bytes(b"keep")
    args = SimpleNamespace(panel=tmp_path)
    first, digest = inputs.prepare_site(args, row, selection, start)
    assert first["status"] == "failed" and first["stage"] == "bundle"
    assert "interrupted" in first["reason"]
    assert inputs.prepare_site(args, row, selection, start) == (first, digest)
    assert (partial / "partial-byte").read_bytes() == b"keep"
    assert first["bundle_receipt_sha256"] == sha(tmp_path / "bundle-receipts" / f"{site}.json")


def test_all_terminal_receipts_are_sealed_in_original_order(tmp_path):
    rows, selection, start = prepare_synthetic_panel(tmp_path)
    args = SimpleNamespace(panel=tmp_path)
    for i, row in enumerate(rows):
        path, _ = inputs.paths(tmp_path, row["site"])
        status = "excluded" if i % 2 == 0 else "failed"
        write(
            path,
            dict(
                site=row["site"],
                group="confirm",
                selection=selection,
                block=row["block"],
                status=status,
                reason="synthetic rejection",
            ),
        )
        record, _ = inputs.prepare_site(args, row, selection, start)
        assert record["status"] == status
    inputs.finalize(args, rows, selection, start, dict(cpu_s=0.1, wall_s=0.2))
    report = read_json(tmp_path / "inputs.json")
    marker = read_json(tmp_path / "inputs-complete.json")
    assert report["counts"] == {"admitted": 0, "excluded": 8, "failed": 8}
    assert list(report["receipts"]) == [r["site"] for r in rows]
    assert marker == {"run": sha(tmp_path / "inputs.json")}
    assert report["cost"]["cases"]["recorded"] == 0
    inputs.finalize(args, rows, selection, start, dict(cpu_s=0.2, wall_s=0.3))
    assert marker == read_json(tmp_path / "inputs-complete.json")
    _, path = inputs.paths(tmp_path, rows[0]["site"])
    record = read_json(path)
    write(path, dict(record, reason="tampered rejection"))
    with pytest.raises(ValueError, match="immutable final input report changed"):
        inputs.finalize(args, rows, selection, start, dict(cpu_s=0.0, wall_s=0.0))


def test_admitted_case_requires_same_native_bundle_and_numeric_file_hashes(tmp_path):
    rows, selection, start = prepare_synthetic_panel(tmp_path)
    row = rows[0]
    site = row["site"]
    bundle, case, weather = (tmp_path / p / site for p in ("bundles", "cases", "weather"))
    for folder in (bundle, case, weather, case / "weather"):
        folder.mkdir()
    deck, checkpoint, initial, atmosphere = b"deck", b"checkpoint", b"initial", b"weather"
    original = tmp_path / "original.def"
    original.write_bytes(deck)
    for folder in (bundle, case, weather):
        (folder / "used_run.def").write_bytes(deck)
    (bundle / "start.pkl").write_bytes(checkpoint)
    (case / "initial.npz").write_bytes(initial)
    for folder in (case / "weather", weather):
        (folder / "atmosphere.npz").write_bytes(atmosphere)
    params, arjv = [1, 2, 3, 4], 0.7
    years = [
        dict(
            year=year,
            days=365,
            first=archive_panel.CLOCK + i * 365 * 48 + 1,
            last=archive_panel.CLOCK + (i + 1) * 365 * 48,
            forcing_sha256=f"forcing-{year}",
            first_forcing=dict.fromkeys(archive_panel.FIRST_FIELDS, "synthetic"),
        )
        for i, year in enumerate(archive_panel.YEARS)
    ]
    forcing_path = tmp_path / "receipts/forcing.json"
    write(forcing_path, dict(years={str(y["year"]): {"sha256": y["forcing_sha256"]} for y in years}))
    start.update(forcing=sha(forcing_path), forcing_start=years[0]["forcing_sha256"], config="config-sha")
    manifest = dict(
        format=1,
        site_code=site,
        panel_selection=selection,
        physics=inputs.PHYSICS,
        mode="control",
        name="control",
        deck=sha(bundle / "used_run.def"),
        config=start["config"],
        start=dict(
            site=site,
            initial_clock=archive_panel.CLOCK,
            year=archive_panel.YEAR,
            forcing_sha256=start["forcing_start"],
            checkpoint_sha256=sha(bundle / "start.pkl"),
            parameter_readback=params,
        ),
        history=dict(
            archive="archive",
            archive_sha256="archive-sha",
            original_deck_path=str(original),
            original_deck_sha256=sha(original),
        ),
    )
    write(bundle / "manifest.json", manifest)
    manifest_sha = sha(bundle / "manifest.json")
    bundle_path, case_path = inputs.paths(tmp_path, site)
    write(
        bundle_path,
        dict(
            site=site,
            group="confirm",
            selection=selection,
            block=row["block"],
            status="admitted",
            bundle=str(bundle),
            manifest_sha256=manifest_sha,
            history=manifest["history"],
            parameters=params,
            arjv=arjv,
        ),
    )
    checks = dict(parameters=params, arjv=arjv)
    met = dict(
        inputs={k: manifest[k] for k in ("physics", "deck", "config", "start")},
        counts=archive_panel.COUNTS,
        years=years,
        forcing=sha(weather / "atmosphere.npz"),
    )
    for folder in (case / "weather", weather):
        write(folder / "run.json", met)
    meta = dict(
        native_manifest=manifest_sha,
        bundle=manifest,
        initial=sha(case / "initial.npz"),
        weather=sha(weather / "run.json"),
        checks=checks,
    )
    write(case / "case.json", meta)
    expected = dict(
        site=site,
        group="confirm",
        selection_sha256=selection,
        status="admitted",
        bundle_receipt_sha256=sha(bundle_path),
        bundle_sha256=manifest_sha,
        forcing_receipt_sha256=start["forcing"],
        case=str(case),
        weather=str(weather),
        case_sha256=sha(case / "case.json"),
        initial_sha256=meta["initial"],
        weather_sha256=meta["weather"],
        atmosphere_sha256=met["forcing"],
        checks=checks,
        years=years,
        days=2190,
    )
    write(case_path, expected)
    assert inputs.checked_case(tmp_path, row, selection, start) == (expected, sha(case_path))
    (case / "weather/atmosphere.npz").write_bytes(b"tampered")
    with pytest.raises(AuditError, match="SHA-256 mismatch"):
        inputs.checked_case(tmp_path, row, selection, start)
