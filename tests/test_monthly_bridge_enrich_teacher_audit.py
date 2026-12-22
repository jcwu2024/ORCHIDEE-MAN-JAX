from pathlib import Path

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_enrich_reference as ref
from research.monthly_coarse_graining import bridge_enrich_teacher_audit as audit


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    audit.write(path, value)
    return audit.sha(path)


def test_inputs_bind_metadata_and_keep_payload_verification_scope(tmp_path):
    evidence = audit.Inputs(tmp_path)
    meta = tmp_path / "run.json"
    stamp = write_json(meta, {"status": "checked"})
    assert evidence.read(meta, stamp) == {"status": "checked"}
    raw = tmp_path / "foo.npz"
    raw.write_bytes(b"old")
    original = audit.sha(raw)
    evidence.payload(raw, original, 3, teacher=True)
    evidence.unchanged()
    assert evidence.files["foo.npz"]["mode"] == "independent_B23_readback_sha256"
    assert evidence.files["run.json"]["mode"] == "metadata_sha256"
    raw.write_bytes(b"new")
    # Raw scientific bytes were already independently verified; this audit
    # authenticates that recorded digest and size, not a second raw readback.
    evidence.unchanged()
    raw.write_bytes(b"longer")
    with pytest.raises(ValueError, match="size changed"):
        evidence.unchanged()
    raw.write_bytes(b"old")
    meta.write_bytes(meta.read_bytes().replace(b"checked", b"changed"))
    with pytest.raises(ValueError, match="digest changed"):
        evidence.unchanged()


def synthetic_tables():
    source = dict(co2=[318.57, 319.17, 319.56, 320.88, 321.62, 322.48])
    tables = dict(sites=[], arms=[], exposure=[], zero_fields=[])
    for site, group in (("first", "fit"), ("second", "long"), ("third", "short")):
        role = "fit" if group == "fit" else "diagnostic"
        tables["sites"].append(dict(site=site, group=group, status="admitted", zero_control=True))
        jobs = ref.expected_runs(role)
        for factor, arm in jobs:
            table = dict(
                site=site,
                group=group,
                factor=ref.factor_key(factor),
                arm=arm,
                status="checked",
                fields=54,
                last_clock=ref.CLOCK + ref.DAYS * 48,
                readback_exact=True,
                new_payload_bytes=0 if factor == 1.0 else 10,
                min_soil_K=290.0,
            )
            table.update({f"closure_{k}": 1e-12 for k in ref.CLOSURES})
            tables["arms"].append(table)
        exposures = {ref.factor_key(f): ref.expected_exposure(source, f) for f, _ in jobs}
        tables["exposure"].extend(audit.exposure_rows(site, group, exposures, source))
        tables["zero_fields"].extend(
            dict(site=site, field=f"f{i}", exact=True, max_abs=0.0, mismatches=None) for i in range(audit.FIELDS)
        )
        tables["zero_fields"].extend(
            dict(site=site, field=k, exact=True, max_abs=None, mismatches=0)
            for k in ("zero_gpp_steps", "zero_gpp_days")
        )
    return tables


def test_coverage_concentration_and_physical_gates_are_audited():
    tables = synthetic_tables()
    expected = {"fit": 1, "long": 1, "short": 1}
    summary = audit.summarize_tables(tables, expected)
    assert (summary["sites"], summary["trajectory_arms"], summary["zero_controls"], summary["new_labels"]) == (
        3,
        12,
        3,
        9,
    )
    assert summary["factor_labels"] == {"1.1": 2, "1.2": 7}
    assert summary["exposures"] == 8 and summary["new_label_bytes"] == 90
    assert summary["concentration"]["1.2"]["actual_1968"] == 322.48 * 1.2
    assert summary["zero_comparisons"] == 168 and summary["zero_mismatches"] == 0
    tables["arms"][0]["closure_energy"] = 1e-7
    with pytest.raises(ValueError, match="physical closure"):
        audit.summarize_tables(tables, expected)
    tables["arms"][0]["closure_energy"] = 1e-12
    tables["exposure"][0]["network_sha"] = "bad"
    with pytest.raises(ValueError, match="concentration"):
        audit.summarize_tables(tables, expected)
    tables["exposure"][0]["network_sha"] = tables["exposure"][0]["physical_sha"]
    tables["arms"].pop()
    with pytest.raises(ValueError, match="arm and exposure roster"):
        audit.summarize_tables(tables, expected)


def test_zero_comparison_preserves_fields_and_both_gpp_masks():
    array = {f"f{i}": dict(shape=[2, 48], dtype="<f8", sha=f"sample-{i}") for i in range(audit.FIELDS)}
    checks = {name: dict(max_abs=0.0, exact=True) for name in array}
    checks.update({k: dict(mismatches=0, exact=True) for k in ("zero_gpp_steps", "zero_gpp_days")})
    control = dict(comparison=dict(fields=checks), actual_fields=array, original_fields=array)
    rows = audit.zero_rows("site", control)
    assert len(rows) == audit.FIELDS + 2
    assert rows[0]["actual_sha"] == rows[0]["original_sha"] and rows[0]["shape"] == "2x48"
    assert rows[-1]["mismatches"] == 0 and "actual_sha" not in rows[-1]
    checks.pop("zero_gpp_days")
    with pytest.raises(ValueError, match="GPP masks"):
        audit.zero_rows("site", control)


def test_original_provenance_and_configured_but_inactive_routing(tmp_path):
    site = "001.0-001.0"
    base = tmp_path / "ordinary"
    case_path = base / "cases" / site
    label_path = base / "labels" / site
    bundle_path = base / "bundles" / site
    for p in (case_path / "weather", label_path, bundle_path):
        p.mkdir(parents=True)
    deck = bundle_path / "used_run.def"
    deck.write_text("DOWNREGULATION_CO2 = n\nRIVER_ROUTING = y\n", encoding="utf8")
    params = [50.0, 0.25, 0.2, 8.0]
    bundle = dict(
        physics=ref.PHYSICS,
        site_code=site,
        deck=audit.sha(deck),
        config="config",
        panel_selection="source-selection",
        start=dict(site=site, parameter_readback=params, checkpoint_sha256="checkpoint"),
    )
    bm = write_json(bundle_path / "manifest.json", bundle)
    initial = case_path / "initial.npz"
    atmosphere = case_path / "weather/atmosphere.npz"
    initial.write_bytes(b"restart")
    atmosphere.write_bytes(b"forcing")
    co2 = [318.57, 319.17, 319.56, 320.88, 321.62, 322.48]
    weather = dict(
        forcing=audit.sha(atmosphere),
        years=[dict(year=y, co2=c) for y, c in zip(ref.YEARS, co2, strict=True)],
        counts=[365] * 6,
        inputs={k: bundle[k] for k in ("physics", "deck", "config", "start")},
    )
    w = write_json(case_path / "weather/run.json", weather)
    case = dict(initial=audit.sha(initial), weather=w, native_manifest=bm, bundle=bundle)
    c = write_json(case_path / "case.json", case)
    origin = dict(case=c, initial=case["initial"], weather=w, forcing=weather["forcing"], bundle=bundle, mode="control")
    admission = dict(
        site=site,
        group="train",
        status="admitted",
        case_sha256=c,
        initial_sha256=case["initial"],
        weather_sha256=w,
        atmosphere_sha256=weather["forcing"],
        bundle_sha256=bm,
        selection_sha256=bundle["panel_selection"],
        checks=dict(parameters=params, arjv=2.75),
    )
    receipt = write_json(base / "receipts" / (site + ".json"), admission)
    arms = {}
    for name in ref.ARMS:
        target = label_path / (name + ".npz")
        target.write_bytes(name.encode())
        arms[name] = dict(
            sha=audit.sha(target),
            parameters=(np.asarray(params) * np.asarray(ref.native.ARMS[name])).tolist(),
            multipliers=list(ref.native.ARMS[name]),
            annual=[dict(year=1963)],
        )
    report = dict(
        origin=origin,
        days=ref.DAYS,
        source=ref.scripts(ref.old.PHYSICAL_SOURCE),
        script=ref.scripts(("daily_labels",)),
        arms=arms,
    )
    r = write_json(label_path / "run.json", report)
    declared = dict(
        pool="test",
        case_folder="ordinary",
        label_folder="ordinary",
        case_receipt=receipt,
        case=c,
        report=r,
        base=arms["base"]["sha"],
        arms={k: a["sha"] for k, a in arms.items()},
    )
    selection = {"roster": {site: dict(site=site, status="admitted", **declared)}}
    source = dict(
        origin=origin,
        co2=co2,
        parameters=params,
        arjv=2.75,
        atmosphere_bytes=atmosphere.stat().st_size,
        co2_flags={"DOWNREGULATION_CO2": False, "RIVER_ROUTING": True, "routing_active": False},
        original=dict(
            report=r,
            daily=declared["base"],
            name="base",
            parameters=params,
            annual=arms["base"]["annual"],
            bytes=(label_path / "base.npz").stat().st_size,
        ),
        ordinary={k: {n: a[n] for n in ("sha", "parameters", "multipliers")} for k, a in arms.items()},
    )
    evidence = audit.Inputs(tmp_path)
    row = audit.source_receipts(tmp_path, site, declared, source, selection, evidence)
    assert row["source_case"] == c and row["source_base"] == declared["base"]
    assert row["source_checkpoint"] == "checkpoint"
    assert len([v for v in evidence.files.values() if v["mode"] == "original_source_receipt_sha256"]) == 7
    bad = dict(source, co2_flags=dict(source["co2_flags"], routing_active=True))
    with pytest.raises(ValueError, match="source provenance"):
        audit.source_receipts(tmp_path, site, declared, bad, selection, audit.Inputs(tmp_path))


def test_worker_costs_and_archive_bytes_do_not_double_count(tmp_path, monkeypatch):
    monkeypatch.setattr(ref, "BASE", Path("enrich"))
    folder = ref.folder_of(tmp_path)
    evidence = audit.Inputs(tmp_path)
    for path in [
        folder / name
        for name in (
            "contract.json",
            "run.json",
            "complete.json",
            "verification/attempt-0001/run.json",
            "verification/attempt-0001/complete.json",
        )
    ]:
        write_json(path, {})
        evidence.measured(path)
    sites = []
    for i in range(2):
        path = folder / f"sites/{i}/run.json"
        write_json(path, {})
        evidence.measured(path)
        sites.append(
            dict(
                cpu_s=20.0,
                wall_s=25.0,
                verification_cpu_s=4.0,
                verification_wall_s=4.5,
                bytes=path.stat().st_size,
                files=1,
            )
        )
    workers = []
    for i in range(5):
        path = folder / f"workers/{i}/run.json"
        write_json(path, {})
        evidence.measured(path)
        workers.append(
            dict(cpu_s=10.0, wall_s=12.0, peak_mib=20.0 + i, private_mib=25.0 + i, bytes=path.stat().st_size, files=1)
        )
    collection = dict(
        invocations=5,
        incomplete=0,
        cpu_s=50.0,
        worker_wall_s=60.0,
        peak_mib=24.0,
        private_mib=29.0,
        bytes=sum(x["bytes"] for x in workers),
    )
    teacher = dict(
        collection_costs=collection,
        finalization=dict(cpu_s=2.0, wall_s=3.0, peak_mib=7.0, private_mib=8.0),
        summary=dict(attempt_cpu_s=40.0, attempt_wall_s=50.0, bytes=sum(x["bytes"] for x in sites)),
        cpu=19,
        git="x",
    )
    verification = dict(cpu_s=10.0, wall_s=11.0, peak_mib=9.0, private_mib=12.0, cpu=19, git="y")
    stages, totals, storage = audit.costs(teacher, verification, sites, workers, evidence, tmp_path)
    assert totals["cpu_s"] == 62.0 and totals["wall_s_sum"] == 74.0
    assert totals["overhead"] == dict(
        collection_cpu_s=10.0, collection_wall_s=10.0, verification_cpu_s=2.0, verification_wall_s=2.0
    )
    assert storage["total"] == dict(files=12, bytes=24)
    assert sum(x["files"] for x in stages) == storage["total"]["files"]


def test_per_arm_export_checks_native_metadata_and_independent_readback():
    site = "s"
    params = [50.0, 0.25, 0.2, 8.0]
    annual = [
        dict(
            year=y,
            days=365,
            sums=dict(GPP=1.0, NPP=0.6, resp_maint=0.3, resp_growth=0.1),
            endpoint=dict(AGB=3.0, BGB=4.0),
            means=dict(GPP=1.0 / 365, NPP=0.6 / 365, AGB=3.0, BGB=4.0, resp_maint=0.3 / 365, resp_growth=0.1 / 365),
            zero_gpp=0,
        )
        for y in ref.YEARS
    ]
    source = dict(
        origin=dict(case="original"),
        parameters=params,
        arjv=2.5,
        co2=[318.57, 319.17, 319.56, 320.88, 321.62, 322.48],
        ordinary={"base": {"sha": "old-base"}},
        original=dict(annual=annual),
    )
    exposures = {key: ref.expected_exposure(source, value) for key, value in ref.FACTORS.items()}
    fields = [f"field{i}" for i in range(audit.FIELDS)]

    def metrics(factor):
        return dict(
            factor=factor,
            arm="base",
            parameters=params,
            multipliers=[1.0] * 4,
            arjv=2.5,
            exposure=exposures[ref.factor_key(factor)]["physical"]["sha"],
            closure=dict.fromkeys(ref.CLOSURES, 1e-12),
            annual=annual,
            annual_delta_from_original_base=ref.directions.annual_delta(annual, annual),
            last_clock=ref.CLOCK + ref.DAYS * 48,
            min_soil_K=290.0,
            active=100,
            zero_days=0,
            build=dict(reused=factor != 1.0, lower={"cpu_s": 1.0}, compile={"cpu_s": 2.0}),
            timing=dict(cpu_s=4.0, wall_s=5.0),
        )

    zero = dict(
        certified=True,
        metrics=metrics(1.0),
        actual_fields=dict.fromkeys(fields, {}),
        comparison=dict(exact=True, failed=[], fields={x: dict(exact=True, max_abs=0.0) for x in fields}),
        cpu_s=8.0,
        wall_s=9.0,
    )
    row = dict(role="diagnostic", group="short", report="report", arms={key: {"base": key} for key in ("1.1", "1.2")})
    manifest = dict(
        control=zero, exposures=exposures, origin={"case": "derived"}, original=source, arms={}, readbacks={}
    )
    verified = dict(zero=dict(status="checked", certified=True, exact=True, failed=[]), arms={})
    attempt = dict(files={})
    for factor in (1.1, 1.2):
        k, name = ref.factor_key(factor), ref.arm_key(factor, "base")
        manifest["arms"][name] = dict(metrics(factor), sha=k)
        manifest["readbacks"][name] = dict(sha=k, exact=True, fields=fields, cpu_s=6.0, wall_s=7.0)
        verified["arms"][k] = {"base": dict(status="checked", sha=k, report="report", fields=audit.FIELDS)}
        attempt["files"][name + ".npz"] = dict(sha=k, bytes=13)
    rows = audit.arm_rows(site, row, manifest, attempt, verified)
    assert [v["factor"] for v in rows] == ["1.0", "1.1", "1.2"]
    assert [v["new_payload_bytes"] for v in rows] == [0, 13, 13]
    assert [v["build_cpu_s"] for v in rows] == [3.0, 0.0, 0.0]
    assert rows[0]["gpp_total"] == 6.0 and rows[0]["final_BGB"] == 4.0
    manifest["arms"]["c110-base"]["exposure"] = "wrong"
    with pytest.raises(ValueError, match="schema and concentration"):
        audit.arm_rows(site, row, manifest, attempt, verified)
