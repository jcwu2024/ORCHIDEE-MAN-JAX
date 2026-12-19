from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import archive_panel, compact_archive, compact_driver
from research.monthly_coarse_graining import forward_inputs as forward
from research.monthly_coarse_graining.compact_audit import AuditError, array_sha, read_json, sha
from research.monthly_coarse_graining.fit_horizon import write
from research.monthly_coarse_graining.fit_water import scripts


def fixed_rows():
    return [
        dict(
            site=site,
            group="confirm",
            block=list(compact_archive.block(site)),
            coordinate=list(compact_archive.coordinate(site)),
            static={"failures": []},
            origin=dict(
                batch=1,
                archive="archive",
                archive_sha256="archive-sha",
                archive_bytes=1,
                receipt="receipt",
                receipt_sha256="receipt-sha",
                checkpoint=None,
            ),
        )
        for site in [f"{5 + 20 * i:03d}.0-095.0" for i in range(16)]
    ]


def test_disjoint_fixed_shards_and_repeatable_stop_limit():
    rows = fixed_rows()
    a = forward.shard_rows(rows, 0)
    b = forward.shard_rows(rows, 1)
    assert [row for pair in zip(a, b, strict=True) for row in pair] == rows
    assert len(a) == len(b) == 8
    assert forward.shard_rows(rows, 1, 2) == b[:2]
    assert forward.shard_rows(rows, 1, 2) == b[:2]
    with pytest.raises(ValueError, match="stop limit"):
        forward.shard_rows(rows, 0, 9)
    with pytest.raises(ValueError, match="denominator"):
        forward.shard_rows(rows[:-1], 0)


def synthetic_weather():
    n = 2 * 365
    values = dict(
        zlev=10,
        zlevuv=10,
        u=0,
        v=0,
        qair=0.01,
        temp_air=285,
        pb=1000,
        precip_rain=0,
        lwdown=400,
        swdown=30,
        ccanopy=310,
        precip_snow=0,
    )
    candidate = {
        k: np.full((n, 48), values[k], dtype=np.float64) for k in (*compact_driver.Atmosphere._fields, "precip_snow")
    }
    candidate["ccanopy"][365:] = 312
    candidate.update(
        istp=forward.CLOCK + 1 + np.arange(n * 48).reshape(n, 48),
        new_year=np.arange(n) % 365 == 0,
        salinity=np.array([0.0]),
        tide_height=np.zeros((1, 584)),
    )
    reference = {k: (a.copy() if k in ("salinity", "tide_height") else a[:365].copy()) for k, a in candidate.items()}
    annual = []
    for i, co2 in enumerate((310, 312)):
        first = {}
        for k in archive_panel.FIRST_FIELDS:
            value = candidate[k]
            arr = np.repeat(value[None], 48, axis=0) if k in ("salinity", "tide_height") else value[i * 365]
            first[k] = array_sha(arr)
        annual.append(dict(year=1963 + i, days=365, co2=co2, first_forcing=first))
    return reference, candidate, annual


def test_weather_exact_prefix_full_clock_warm_and_annual_first_fields():
    reference, candidate, annual = synthetic_weather()
    counts = [365, 365]
    result = forward.verify_weather_arrays(reference, candidate, annual, counts)
    assert result["pass_all"] and result["prefix_days"] == 365 and result["days"] == 730
    assert result["last_clock"] == forward.CLOCK + 48 * 730
    candidate["temp_air"][2, 0] += 0.5
    with pytest.raises(ValueError, match="prefix differs"):
        forward.verify_weather_arrays(reference, candidate, annual, counts)
    candidate["temp_air"][2, 0] = reference["temp_air"][2, 0]
    candidate["temp_air"][370, 2] = 273.15
    with pytest.raises(ValueError, match="warm no-snow forcing"):
        forward.verify_weather_arrays(reference, candidate, annual, counts)
    candidate["temp_air"][370, 2] = 285
    candidate["qair"][365, 0] += 0.001
    with pytest.raises(ValueError, match="first forcing"):
        forward.verify_weather_arrays(reference, candidate, annual, counts)
    candidate["qair"][365, 0] = reference["qair"][0, 0]
    candidate["ccanopy"][400, 0] = 313
    with pytest.raises(ValueError, match="annual CO2"):
        forward.verify_weather_arrays(reference, candidate, annual, counts)
    candidate["ccanopy"][400, 0] = 312
    candidate["istp"][400, 0] += 1
    with pytest.raises(AssertionError):
        forward.verify_weather_arrays(reference, candidate, annual, counts)


def synthetic_parent(tmp_path):
    panel = tmp_path / "panel"
    panel.mkdir()
    for folder in ("receipts", "bundle-receipts"):
        (panel / folder).mkdir()
    rows = fixed_rows()
    selection_path = panel / "selection.json"
    write(
        selection_path,
        dict(root=str(tmp_path), physics=forward.PHYSICS, groups={"confirm": [r["site"] for r in rows]}, sites=rows),
    )
    selection = sha(selection_path)
    write(panel / "selection-complete.json", dict(run=selection))
    receipts, bundles, records = {}, {}, {}
    for row in rows:
        site = row["site"]
        bundle = panel / "bundle-receipts" / f"{site}.json"
        case = panel / "receipts" / f"{site}.json"
        write(
            bundle,
            dict(
                site=site,
                group="confirm",
                selection=selection,
                block=row["block"],
                status="excluded",
                reason="synthetic exclusion",
            ),
        )
        bundles[site] = sha(bundle)
        write(
            case,
            dict(
                site=site,
                group="confirm",
                selection_sha256=selection,
                status="excluded",
                stage="bundle",
                reason="synthetic exclusion",
                bundle_receipt_sha256=bundles[site],
            ),
        )
        receipts[site] = sha(case)
        records[site] = dict(digest=receipts[site], status="excluded")
    write(panel / "receipts/forcing.json", dict(years={}, config={}))
    forcing = sha(panel / "receipts/forcing.json")
    write(
        panel / "inputs-start.json",
        dict(selection=selection, physics=forward.PHYSICS, root=str(tmp_path), panel=str(panel), forcing=forcing),
    )
    parent_path = panel / "inputs.json"
    write(
        parent_path,
        dict(
            selection=selection,
            complete=True,
            receipts=receipts,
            bundle_receipts=bundles,
            records=records,
            counts=dict(admitted=0, excluded=16, failed=0),
            startup=sha(panel / "inputs-start.json"),
            forcing=forcing,
        ),
    )
    digest = sha(parent_path)
    write(panel / "inputs-complete.json", dict(run=digest))
    return panel, selection, digest, rows


def test_signed_parent_and_read_only_retained_station_failure(tmp_path):
    panel, selection, digest, rows = synthetic_parent(tmp_path)
    parent = forward.signed_parent(panel, selection, digest)
    site = rows[0]["site"]
    origin = forward.check_parent_site(parent, site)
    output = tmp_path / "new-inputs"
    (output / "receipts").mkdir(parents=True)
    path = output / "receipts" / f"{site}.json"
    record = dict(
        **origin.provenance,
        source=scripts(forward.SOURCES),
        status="excluded",
        stage="parent",
        reason=origin.receipt["reason"],
        stages={},
    )
    write(path, record)
    receipt_sha = sha(path)
    assert forward.read_site_from(parent, output, site) == (record, receipt_sha)
    assert sha(path) == receipt_sha
    original_path = panel / "receipts" / f"{site}.json"
    write(original_path, dict(read_json(original_path), reason="modified source reason"))
    with pytest.raises(ValueError, match="signed six-year station lineage"):
        forward.read_site_from(parent, output, site)
    assert sha(path) == receipt_sha
    with pytest.raises(AuditError, match="SHA-256 mismatch"):
        forward.signed_parent(panel, selection, "incorrect SHA")


def test_interrupted_attempt_retains_log_and_partial_output(tmp_path):
    site = fixed_rows()[0]["site"]
    origin = forward.Origin({"site": site}, {}, None, {"site": site, "selection": "synthetic"})
    source = {"forward_inputs": "synthetic"}
    folder, path, log = forward.stage_paths(tmp_path, site, "weather")
    for directory in (folder, path.parent, log.parent):
        directory.mkdir(parents=True)
    (folder / "run.json").write_text("{}", encoding="utf8")
    log.write_text("worker interrupted\n", encoding="utf8")
    identity = forward.stage_identity(origin, source, "weather")
    write(path, dict(**identity, directory=str(folder), status="running"))
    with pytest.raises(forward.StageFailure, match="interrupted prior stage"):
        forward.run_stage(SimpleNamespace(output=tmp_path), origin, source, "weather", {})
    record = read_json(path)
    assert record["status"] == "failed" and record["log_sha256"] == sha(log)
    assert (folder / "run.json").read_text(encoding="utf8") == "{}"
    digest = sha(path)
    with pytest.raises(forward.StageFailure, match="interrupted prior stage"):
        forward.run_stage(SimpleNamespace(output=tmp_path), origin, source, "weather", {})
    assert sha(path) == digest
    log.write_text("changed\n", encoding="utf8")
    with pytest.raises(AuditError, match="SHA-256 mismatch"):
        forward.checked_stage(tmp_path, site, "weather", identity, digest)


def test_warm_failure_is_only_classified_from_actual_exception():
    assert forward.failure_status("Traceback\nValueError: warm no-snow forcing\n") == "excluded"
    assert forward.failure_status('    verify(x, "warm no-snow forcing")\nTypeError: bad input\n') == "failed"
    assert forward.failure_status("Exit status 88\n") == "failed"


def test_source_files_bind_48_original_signatures_and_co2(tmp_path):
    forcing_dir = tmp_path / "data/forcing"
    forcing_dir.mkdir(parents=True)
    for year in forward.YEARS:
        (forcing_dir / f"cruncep_twodeg_{year}.nc").write_text(f"synthetic {year}", encoding="utf8")
    config = tmp_path / "configs/orchidee_man_250919.yaml"
    config.parent.mkdir()
    config.write_text("synthetic config", encoding="utf8")
    co2 = tmp_path / forward.CO2_FILE
    co2.parent.mkdir(parents=True)
    co2.write_text("\n".join(f"{year} {year / 10:.1f}" for year in forward.YEARS), encoding="utf8")
    parent = SimpleNamespace(
        root=tmp_path,
        startup={"config": sha(config)},
        forcing=dict(
            config=archive_panel.stable_file(config),
            years={
                str(y): archive_panel.stable_file(forcing_dir / f"cruncep_twodeg_{y}.nc") for y in archive_panel.YEARS
            },
        ),
    )
    record = forward.source_files(parent)
    assert list(record["years"]) == [str(y) for y in forward.YEARS]
    assert len(record["annual_co2"]) == 48 and record["annual_co2"]["2010"] == 201.0
    assert record["co2"]["sha256"] == sha(co2)
    assert forward.source_files(parent) == record
    (forcing_dir / "cruncep_twodeg_1963.nc").write_text("changed source", encoding="utf8")
    with pytest.raises(ValueError, match="original six-year forcing file changed"):
        forward.source_files(parent)


def test_case_rebuild_checks_exact_initial_and_embedded_weather(tmp_path):
    site = fixed_rows()[0]["site"]
    parent = SimpleNamespace(panel=tmp_path / "panel")
    old_folder, folder, weather = parent.panel / "cases" / site, tmp_path / "case", tmp_path / "weather"
    for directory in (old_folder, folder, folder / "weather", weather):
        directory.mkdir(parents=True, exist_ok=True)
    deck = folder / "used_run.def"
    deck.write_bytes(b"synthetic original deck")
    params = [0.1, 0.2, 0.3, 0.4]
    initial = dict(
        params=np.array(params),
        **{"column.clock": np.array(forward.CLOCK), "site.heat.njsc": np.array([2]), "site.arjv": np.array(0.7)},
    )
    for d in (old_folder, folder):
        np.savez_compressed(d / "initial.npz", **initial)
    manifest = dict(deck=sha(deck), package="synthetic-package", start=dict(parameter_readback=params))
    shared = dict(
        format=1,
        bundle=manifest,
        native_manifest="synthetic-manifest",
        checks=dict(arjv=0.7),
        source={"synthetic": "source"},
        physics=forward.PHYSICS,
        runtime=dict(source_sha256=manifest["package"], backend="cpu", x64=True),
    )
    write(old_folder / "case.json", dict(**shared, initial=sha(old_folder / "initial.npz"), weather="old-weather"))
    atmosphere = weather / "atmosphere.npz"
    atmosphere.write_bytes(b"synthetic weather")
    write(weather / "run.json", dict(forcing=sha(atmosphere)))
    (folder / "weather/atmosphere.npz").write_bytes(atmosphere.read_bytes())
    (folder / "weather/run.json").write_bytes((weather / "run.json").read_bytes())
    candidate_meta = dict(**shared, initial=sha(folder / "initial.npz"), weather=sha(weather / "run.json"))
    write(folder / "case.json", candidate_meta)
    write(folder / "export.json", dict(case=sha(folder / "case.json"), days=forward.DAYS, fields=len(initial)))
    origin = forward.Origin(
        dict(site=site),
        dict(case_sha256=sha(old_folder / "case.json")),
        manifest,
        dict(native_manifest=shared["native_manifest"]),
    )
    weather_report = dict(new_receipt=sha(weather / "run.json"), new_forcing=sha(atmosphere))
    verified = forward.verify_case(parent, origin, folder, weather, weather_report)
    assert verified["pass_all"] and verified["arjv"] == 0.7 and verified["case"] == sha(folder / "case.json")
    # Re-signing a changed candidate file still cannot pass the frozen exact prefix.
    np.savez_compressed(folder / "initial.npz", **dict(initial, **{"site.arjv": np.array(0.71)}))
    write(folder / "case.json", dict(candidate_meta, initial=sha(folder / "initial.npz")))
    with pytest.raises(ValueError, match="initial numeric tree differs"):
        forward.verify_case(parent, origin, folder, weather, weather_report)
