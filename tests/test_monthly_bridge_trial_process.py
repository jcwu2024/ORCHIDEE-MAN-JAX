from copy import deepcopy
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_trial_process as r


def fixture(step=232, long_count=8):
    sites = [r.trace.REFERENCE, *(f"site-{i}" for i in range(57))]
    data = SimpleNamespace(rows=dict.fromkeys(sites, {}), extended=sites[:8], evidence={"physical": "same"})
    ident = {"runtime": "synthetic"}
    network = r.trace.seed_fit.configuration("expanded", "short", "m48", 43)
    years = {site: 24 if i < long_count else 6 for i, site in enumerate(sites)}
    roster = dict(group="train", rows=[dict(site=site, status="admitted") for site in sites])
    meta = dict(
        task="expanded",
        mode="extended",
        variant="m48",
        completed=step,
        control=False,
        runtime=ident,
        network=network,
        parameters=r.PARAMETERS,
        physics=r.trace.replay.PHYSICS,
        arms=list(r.read.ARMS),
        roster=roster,
        contract=dict(seed=43, years=years, protocol="synthetic-fit"),
    )
    ck = dict(step=step, network=network, report="fit", weights="weights")
    return data, ident, meta, ck


@pytest.mark.parametrize("step,long_count", ((1450, 8), (232, 8), (232, 20)))
def test_supported_final_m48_training_scopes(step, long_count):
    data, ident, meta, ck = fixture(step, long_count)
    r.model_scope(meta, set(data.rows), ck, 43, ident, data)
    bad = deepcopy(meta)
    bad["contract"]["years"][data.extended[0]] = 6
    with pytest.raises(ValueError, match="actual training windows"):
        r.model_scope(bad, set(data.rows), ck, 43, ident, data)


def test_registry_expansion_does_not_enter_static_eval_source():
    assert "bridge_trials" not in r.source_ids()
    assert "bridge_trial_process" in r.source_ids()
    assert r.site_trace is r.direction.site_trace
    with pytest.raises(ValueError, match="name and seed"):
        r.location("root", "../escape", 43)


def test_site_reporting_keeps_actual_train_years_and_zero_response(monkeypatch):
    data, ident, meta, ck = fixture(232, 20)
    sites = list(data.rows)
    longer = sites[10]
    record = dict(mode="trial", seed=43, sites=sites, training_windows=meta["contract"]["years"])
    values = dict(h_mae=0.2, response_supply_error_abs=0.12, response_supply_physical_abs=0.2, A=1.0, B=2.0, D=3.0)
    scores = {("trial", 43, longer): values}
    levels = {("trial", 43, longer, "base"): dict(h_mae=0.2)}
    seen = {(site, arm): "ok" if site == longer else "failed" for site in sites for arm in r.read.ARMS}
    failures = {
        ("trial", 43, site, arm): dict(reason="synthetic failure")
        for (site, arm), status in seen.items()
        if status == "failed"
    }
    monkeypatch.setattr(r.b10, "process_fields", lambda tables: (levels, {}, scores))
    outcome = r.summarize(record, dict(failures=failures), seen, dict(rows=5, memory=5))
    site_row = next(row for row in outcome["SITES"] if row["site"] == longer)
    assert site_row["cohort"] == "other50" and site_row["training_years"] == 24 and site_row["complete"]
    assert site_row["h_zero_response_mae"] == 0.2 and site_row["h_response_minus_zero"] == pytest.approx(-0.08)
    assert len(outcome["SITES"]) == 58 and len(outcome["ATTEMPTS"]) == 290 and len(outcome["FAILURES"]) == 285
    fail = next(row for row in outcome["ATTEMPTS"] if row["site"] == r.trace.REFERENCE)
    assert fail["status"] == "failed" and fail["reason"] == "synthetic failure" and fail["training_years"] == 24


def test_independent_readback_uses_m48_for_any_registered_mode(monkeypatch, tmp_path):
    site = r.trace.REFERENCE
    record = dict(mode="water", seed=43, sites=[site])
    seen = {(site, arm): "ok" if arm == "base" else "failed" for arm in r.read.ARMS}
    supplies = dict(mode="water", seed=43, site=site, arm="base", cohort="long8", root_tv=0.25)
    tables = {name: {} for name in r.TABLES}
    key = r.audit.key(supplies, r.audit.TABLES["supply"])
    tables["supply"][key] = supplies.copy()
    calls = []
    monkeypatch.setattr(r.b10.b5, "inspect_trace", lambda *args: seen)
    monkeypatch.setattr(r, "check_reference_controls", lambda *args: None)
    monkeypatch.setattr(r.b10.b5, "read_tables", lambda *args: tables)
    monkeypatch.setattr(
        r.read, "site_rows", lambda site, data, bundles, current: current["supply"].append(supplies.copy())
    )
    monkeypatch.setattr(r.direction_read, "check_m48_memory", lambda path: calls.append(path.name))
    monkeypatch.setattr(r.b10, "carbon_readback", lambda *args: calls.append("carbon"))
    _, actual, checked = r.independent_readback(tmp_path, record, {}, {})
    assert checked == dict(rows=1, max_abs=0, memory=1) and actual == seen
    assert calls == ["base.npz", "carbon"]
    supplies["root_tv"] = 0.5
    with pytest.raises(ValueError, match="raw process metric"):
        r.independent_readback(tmp_path, record, {}, {})


def test_seal_keeps_model_proof_and_rejects_changed_report(monkeypatch, tmp_path):
    data, ident, meta, ck = fixture(1450, 8)
    model = tmp_path / "fit", meta, ck, {"accepted": "proof"}
    name, seed = "trial", 43
    folder = r.location(tmp_path, name, seed)
    folder.mkdir(parents=True)
    source = r.source_ids()
    monkeypatch.setattr(r, "accepted_model", lambda *args: model)
    monkeypatch.setattr(r.trace, "inputs", lambda *args: data)
    monkeypatch.setattr(r.pair.b5, "control_receipt", lambda *args: "control")
    fields = r.fit_fields(name, seed, model)
    sites = list(data.rows)
    record = dict(
        **fields,
        runtime=ident,
        environment=r.ENV,
        selection=data.evidence,
        sites=sites,
        protocol=r.trace.PLAN_SHA,
        source=source,
        physics=r.trace.replay.PHYSICS,
        receipts=dict.fromkeys(sites, "signed"),
        control="control",
        readback=dict(memory=289),
    )

    def files(names, prefix, counts):
        result = {}
        for key in names:
            path = folder / f"{prefix}{key}.tsv"
            path.write_text("test", encoding="utf8")
            result[key] = dict(count=counts.get(key, 0), sha=r.sha(path))
        return result

    record["files"] = files(r.TABLES, "", dict(supply=289, failures=1))
    record["reports"] = files(r.REPORTS, "BRIDGE_TRIAL_PROCESS_", dict(ATTEMPTS=290, SITES=58))
    r.write(folder / "run.json", record)
    r.write(
        folder / "complete.json",
        dict(run=r.sha(folder / "run.json"), sites=58, attempts=290, successes=289, failures=1),
    )
    assert r.sealed(tmp_path, name, seed, ident)[0]["checkpoint"]["step"] == 1450
    (folder / "BRIDGE_TRIAL_PROCESS_SITES.tsv").write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="report table changed"):
        r.sealed(tmp_path, name, seed, ident)
