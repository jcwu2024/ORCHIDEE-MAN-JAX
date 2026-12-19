"""Synthetic receipt/ledger adversarial checks for the read-only compact audit."""

import hashlib
import json

import numpy as np
import pytest

from research.monthly_coarse_graining import compact_audit as a


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf8")
    return a.sha(path)


def write_bytes(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    return a.sha(path)


def fixture_array(n):
    data = np.zeros((n, len(a.FIELDS)))
    data[:, a.FIELDS.index("biomass")] = 50.0
    data[:, a.FIELDS.index("AGB")] = 2.0
    return data


def run_record(root, years):
    return write_json(root / "run.json", {"years": {str(y): a.sha(root / str(y) / "year.json") for y in years}})


def year_record(root, year, days):
    write_json(root / str(year) / "year.json", {"year": year, "days": days})


def test_unique_complete_prefix_and_partial_overlap(tmp_path):
    x, y = tmp_path / "one", tmp_path / "two"
    year_record(x, 2001, 365)
    year_record(x, 2002, 29)
    run_record(x, [2001, 2002])
    year_record(y, 2002, 365)
    year_record(y, 2003, 365)
    run_record(y, [2002, 2003])

    chosen, ignored = a.select_years([x, y], 2001, 730)
    assert [c.folder for c in chosen] == [x / "2001", y / "2002"]
    assert ignored == [
        {
            "path": str(x / "2002"),
            "year": 2002,
            "days": 29,
            "required_days": 365,
            "reason": "shorter than requested annual interval",
        }
    ]
    chosen, _ = a.select_years([x, y], 2001, 731)
    assert [c.count for c in chosen] == [365, 365, 1]
    with pytest.raises(a.AuditError, match="found 2"):
        a.select_years([x, y], 2001, 394)
    with pytest.raises(a.AuditError, match="found 0"):
        a.select_years([x], 2001, 730)
    with pytest.raises(a.AuditError, match="ordered root sequence"):
        a.select_years([y, x], 2001, 730)
    with pytest.raises(a.AuditError, match="invalid native roots"):
        a.select_years([x, x], 2001, 365)
    year_record(y, 2002, 366)
    run_record(y, [2002, 2003])
    with pytest.raises(a.AuditError, match="malformed annual length"):
        a.select_years([x, y], 2001, 730)


def test_receipt_rejects_mutated_year(tmp_path):
    year_record(tmp_path, 2001, 365)
    run_record(tmp_path, [2001])
    year_record(tmp_path, 2001, 364)
    with pytest.raises(a.AuditError, match="SHA-256 mismatch"):
        a.select_years([tmp_path], 2001, 365)


def ledger(folder, n, clock, data):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "days.jsonl"
    rows = [
        dict(day=i, clock=clock + 48 * i, **dict(zip(a.FIELDS, row.tolist(), strict=True)))
        for i, row in enumerate(data[:n], 1)
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf8")
    return path, rows


@pytest.mark.parametrize("alteration", ["gap", "duplicate", "day", "missing", "nan", "extra"])
def test_ledger_rejects_malformed_even_with_new_hash(tmp_path, alteration):
    path, rows = ledger(tmp_path, 3, 100, fixture_array(3))
    if alteration == "gap":
        rows[1]["clock"] += 48
    elif alteration == "duplicate":
        rows[1]["clock"] -= 48
    elif alteration == "day":
        rows[1]["day"] = 1
    elif alteration == "missing":
        del rows[1]["NPP"]
    elif alteration == "nan":
        rows[1]["NPP"] = float("nan")
    else:
        rows.append(rows[-1])
    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf8")
    with pytest.raises(a.AuditError):
        a.read_ledger(tmp_path, {"days": 3, "initial_clock": 100, "daily_sha256": a.sha(path)})


def test_ledger_hash_is_required(tmp_path):
    path, _ = ledger(tmp_path, 3, 100, fixture_array(3))
    record = {"days": 3, "initial_clock": 100, "daily_sha256": a.sha(path)}
    assert np.array_equal(a.read_ledger(tmp_path, record), fixture_array(3))
    path.write_text("", encoding="utf8")
    with pytest.raises(a.AuditError, match="SHA-256 mismatch"):
        a.read_ledger(tmp_path, record)


def test_compare_reports_first_failure_and_strict_zero_branch():
    native = fixture_array(3)
    compact = native.copy()
    compact[0, 0] = a.ATOL / 2
    compact[1, 1] += a.ATOL * 2
    report = a.compare(compact, native, 2001, 100, offset=365)
    assert not report["pass"]
    assert report["fields"]["GPP"]["above_atol_days"] == 0
    assert report["first_exact_difference"]["index"] == 366
    assert report["first_above_atol"]["day"] == 2
    assert report["first_above_atol"]["year"] == 2002
    assert report["zero_gpp"]["disagreement_days"] == [{"index": 366, "year": 2002, "day": 1, "clock": 100 + 48 * 366}]
    assert report == a.compare(compact, native, 2001, 100, offset=365)
    compact[1, 1] = 0
    report = a.compare(compact, native, 2001, 100, offset=365)
    assert report["all_within_atol"] and not report["pass"]
    compact[0, 0] = 0
    assert a.compare(compact, native, 2001, 100, offset=365)["pass"]


def test_closure_detects_offset_stock():
    values = fixture_array(3)
    assert a.closure(values, 50.0) == {"npp_gC": 0.0, "live_gC": 0.0}
    values[1, a.FIELDS.index("bm_to_litter")] = 0.1
    with pytest.raises(a.AuditError, match="closure failure"):
        a.validate_closure(a.closure(values, 50.0))


def make_fixture(base):
    n = 367
    clock = 718320
    y = 2002
    params = [1.0, 0.5, 0.3, 4.0]
    source = dict.fromkeys(
        ("hybrid_run", "coupled_horizon", "delivery_capture", "compact_prepare", "compact_driver"), "hash"
    )
    case, weather, compact, bundle_folder = (base / p for p in ("case", "case/weather", "compact", "bundle"))
    deck = write_bytes(bundle_folder / "used_run.def", b"deck")
    checkpoint = write_bytes(bundle_folder / "start.pkl", b"start-not-unpickled")
    config = write_bytes(base / "configs/orchidee_man_250919.yaml", b"config")
    ident = {"physics": "physical-tree", "runtime": {"source_sha256": "package", "x64": True}, "precision": "float64"}
    command = ["prepare.py", "--bundle", str(bundle_folder), "--root", str(base)]
    weather.mkdir(parents=True)
    compact.mkdir()
    fields = {key: np.ones((n, 48)) for key in a.ATMOSPHERE}
    fields.update(
        salinity=np.ones(1),
        tide_height=np.ones((1, 584)),
        istp=(clock + np.arange(1, n * 48 + 1)).reshape(n, 48),
        new_year=np.arange(n) % 365 == 0,
    )
    np.savez(weather / "atmosphere.npz", **fields)
    forcing_hash = a.sha(weather / "atmosphere.npz")
    met = []
    for offset, count in ((0, 365), (365, 2)):
        year = y + offset // 365
        path = base / f"cruncep_twodeg_{year}.nc"
        file_sha = write_bytes(path, f"forcing {year}".encode())
        first_forcing = {k: a.array_sha(fields[k][offset]) for k in a.ATMOSPHERE}
        first_forcing.update({k: a.array_sha(np.repeat(fields[k][None], 48, axis=0)) for k in a.STATIC})
        met.append(
            dict(
                year=year,
                days=count,
                first=clock + offset * 48 + 1,
                last=clock + (offset + count) * 48,
                forcing_path=str(path),
                forcing_sha256=file_sha,
                first_forcing=first_forcing,
                co2=1.0,
            )
        )
    start = {
        "site": "synthetic",
        "year": y,
        "initial_clock": clock,
        "parameter_readback": params,
        "checkpoint_sha256": checkpoint,
        "forcing_sha256": met[0]["forcing_sha256"],
    }
    bundle = {
        "format": 1,
        "site_code": "109",
        "physics": "physical-tree",
        "package": "package",
        "start": start,
        "deck": deck,
        "config": config,
        "mode": "control",
        "name": "control",
    }
    manifest_sha = write_json(bundle_folder / "manifest.json", bundle)
    weather_sha = write_json(
        weather / "run.json",
        dict(
            **ident,
            format=1,
            source=source,
            forcing=forcing_hash,
            counts=[365, 2],
            years=met,
            inputs={key: bundle[key] for key in ("physics", "deck", "config", "start")},
        ),
    )
    carbon = np.zeros(21)
    carbon[0] = 50.0
    initial = {
        "column.plant.carbon": carbon,
        "column.clock": np.asarray(clock),
        "site.arjv": np.asarray(2.5),
        "site.tide": fields["tide_height"],
        "params": np.asarray(params),
    }
    np.savez(case / "initial.npz", **initial)
    write_bytes(case / "used_run.def", b"deck")
    initial_sha = a.sha(case / "initial.npz")
    case_sha = write_json(
        case / "case.json",
        dict(
            format=1,
            **ident,
            command=command,
            source=source,
            initial=initial_sha,
            weather=weather_sha,
            bundle=bundle,
            native_manifest=manifest_sha,
            checks=dict(parameters=params, arjv=2.5, deck_sha256=deck),
        ),
    )
    data = fixture_array(n)
    daily = {f"carbon.{k.lower()}": data[:, j] for j, k in enumerate(a.OBS)}
    daily.update(
        {
            "obs": data[:, :6],
            "carbon.valid": np.ones(n, dtype=bool),
            "carbon.live_carbon": data[:, 6],
            "carbon.death": data[:, 8],
            "carbon.turnover": data[:, 9],
            "ledger.heat_min": np.ones(n),
            "clock": clock + 48 * np.arange(1, n + 1),
        }
    )
    daily.update({f"ledger.{name}": np.zeros(n) for name in ("soil", "canopy", "evaporation", "energy")})
    np.savez(compact / "daily.npz", **daily)
    np.savez(compact / "final.npz", **{"column.plant.carbon": carbon, "column.clock": np.asarray(clock + n * 48)})
    origin = {
        "case": case_sha,
        "initial": initial_sha,
        "weather": weather_sha,
        "forcing": forcing_hash,
        "bundle": bundle,
        "mode": "control",
    }
    contract = dict(case=case_sha, mode="control", source=source, parameters=dict(zip(a.PARAMS, params, strict=True)))
    compact_gaps = dict(a.closure(data, 50.0), soil=0.0, canopy=0.0, evaporation=0.0, energy=0.0)
    annual = []
    for offset, count in ((0, 365), (365, 2)):
        rows = data[offset : offset + count]
        annual.append(
            dict(
                year=y + offset // 365,
                days=count,
                zero_gpp=count,
                sums={k: float(rows[:, a.FIELDS.index(k)].sum()) for k in ("GPP", "NPP", "resp_maint", "resp_growth")},
                endpoint={k: float(rows[-1, a.FIELDS.index(k)]) for k in ("AGB", "BGB")},
                means={k: float(rows[:, a.FIELDS.index(k)].mean()) for k in a.OBS},
            )
        )
    write_json(
        compact / "run.json",
        dict(
            **ident,
            format=1,
            source=source,
            offset=0,
            days=n,
            initial_clock=clock,
            last_clock=clock + n * 48,
            origin=origin,
            contract=contract,
            multipliers=[1.0] * 4,
            obs=a.OBS,
            daily=a.sha(compact / "daily.npz"),
            final=a.sha(compact / "final.npz"),
            closure=compact_gaps,
            annual=annual,
            min_soil_K=1.0,
        ),
    )
    native_contract = dict(bundle=manifest_sha, vcmax_scale=1.0, physics=bundle["physics"], scripts=source)
    native_roots = []
    previous_sha = checkpoint
    previous_state = hashlib.sha256(b"start-state").hexdigest()
    for offset, count in ((0, 365), (365, 2)):
        year = y + offset // 365
        root = base / f"native{year}"
        folder = root / str(year)
        native_roots.append(root)
        initial_clock = clock + offset * 48
        daily_path, _ = ledger(folder, count, initial_clock, data[offset : offset + count])
        final_sha = write_bytes(folder / "final.pkl", f"restart {year}".encode())
        final_state = hashlib.sha256(f"state {year}".encode()).hexdigest()
        write_bytes(folder / "used_run.def", b"deck")
        info = dict(
            contract=native_contract,
            year=year,
            days=count,
            initial_clock=initial_clock,
            last_clock=initial_clock + count * 48,
            previous_sha256=previous_sha,
            start_state=previous_state,
            last_state=final_state,
            previous_carbon=50.0,
            arjv=2.5,
            parameters=params,
            restart_sha256=final_sha,
            deck_sha256=deck,
            daily_sha256=a.sha(daily_path),
            closure=dict(npp_gC=0.0, live_gC=0.0),
            sums=dict(GPP=0.0, NPP=0.0, resp_maint=0.0, resp_growth=0.0),
            endpoint=dict(AGB=2.0, BGB=0.0, biomass=50.0),
            gpp_zeros=count,
        )
        info.update({k: met[offset // 365][k] for k in ("forcing_path", "forcing_sha256", "co2", "first_forcing")})
        receipt = write_json(folder / "year.json", info)
        write_json(
            root / "run.json",
            dict(**ident, manifest=bundle, contract=native_contract, command=command, years={str(year): receipt}),
        )
        previous_sha, previous_state = final_sha, final_state
    return compact, case, native_roots


def test_full_audit_supports_complete_prefix_and_raw_forcing_hashes(tmp_path):
    compact, case, roots = make_fixture(tmp_path)
    report = a.audit(compact, case, roots, 366, tmp_path / "audit", verify_forcing_files=True)
    assert report["overall"]["pass"]
    assert report["active_weights_sha256"] is None
    assert report["native_years"][1]["recorded_days"] == 2
    assert report["native_years"][1]["compared_days"] == 1
    assert report["original_forcing_files_rehashed"]
    assert report["full_compact_record_closure"]["live_gC"] == 0
    with np.load(tmp_path / "audit/comparison.npz") as data:
        assert data["compact"].shape == (366, len(a.FIELDS))
    with pytest.raises(a.AuditError, match="existing|already exists"):
        a.audit(compact, case, roots, 366, tmp_path / "audit")


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("previous_sha256", "wrong", "continuation restart hash"),
        ("start_state", "wrong", "continuation state digest"),
        ("parameters", [1.0, 1.0, 1.0, 1.0], "effective parameters"),
        ("initial_clock", 0, "native initial clock"),
        ("co2", 2.0, "source forcing co2"),
    ],
)
def test_full_audit_rejects_incompatible_native_continuation(tmp_path, field, value, match):
    compact, case, roots = make_fixture(tmp_path)
    root = roots[1]
    year = root / "2003/year.json"
    record = a.read_json(year)
    record[field] = value
    manifest = a.read_json(root / "run.json")
    manifest["years"]["2003"] = write_json(year, record)
    write_json(root / "run.json", manifest)
    with pytest.raises(a.AuditError, match=match):
        a.audit(compact, case, roots, 366, tmp_path / "audit")
    assert not (tmp_path / "audit").exists()


def test_full_audit_rejects_mode_mismatch(tmp_path):
    compact, case, roots = make_fixture(tmp_path)
    manifest = a.read_json(roots[0] / "run.json")
    manifest["manifest"]["name"] = "feedback_17_C"
    write_json(roots[0] / "run.json", manifest)
    with pytest.raises(a.AuditError, match="actual forward model mode"):
        a.audit(compact, case, roots, 366, tmp_path / "audit")


def test_full_audit_rejects_mutated_weather_file(tmp_path):
    compact, case, roots = make_fixture(tmp_path)
    (case / "weather/atmosphere.npz").write_bytes(b"bad")
    with pytest.raises(a.AuditError, match="SHA-256 mismatch"):
        a.audit(compact, case, roots, 366, tmp_path / "audit")
