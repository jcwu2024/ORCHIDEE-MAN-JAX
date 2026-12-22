"""Synthetic C1 scope, old reuse, forward dispatch and sealed forecast identity."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

import research.monthly_coarse_graining as modules
from research.monthly_coarse_graining import bridge_scale_eval as scale
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def extra_summary(admitted=10):
    rows = [
        dict(
            site=f"extra-{i}",
            rank=17 + i,
            status="admitted" if i < admitted else "physical_failed",
            physical_verified=i < admitted + 1,
        )
        for i in range(16)
    ]
    return dict(rows=rows, denominator=16, counts={"admitted": admitted}, selection="new-selection")


def synthetic_model(name):
    family, target = scale.MODELS[name]
    seed = 43
    extra = scale.extra_proof(extra_summary(), "f" * 64) if target == 36 else None
    b15 = dict(admitted=[f"b15-{i}" for i in range(12)], report="old-expansion")
    new_slots = [f"extra-{i}" for i in range(16)]
    sites = [*scale.long.SITES, *b15["admitted"], *new_slots, *(f"short-{i}" for i in range(20))]
    admitted = [] if extra is None else [s for s, r in extra["sites"].items() if r["teacher_status"] == "admitted"]
    trained = {*scale.long.MAIN, *b15["admitted"], *admitted}
    years = {s: 24 if s in trained else 6 for s in sites}
    network = scale.evaluator.network(family, seed)
    runtime = dict(backend="cpu", x64=True)
    ck = dict(report="report", weights="weights", network=network, step=1450)
    meta = dict(
        task="expanded",
        mode="extended",
        variant=family,
        runtime=runtime,
        objective="expand",
        phase="fit",
        name=name,
        control=False,
        completed=1450,
        network=network,
        parameters=scale.evaluator.COUNTS[family],
        physics=scale.long.long_panel.PHYSICS,
        arms=list(scale.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=[dict(site=s, status="admitted") for s in sites]),
        starting=dict(step=2900),
        rate=0.00025,
        epochs=10,
        batch=2,
        contract=dict(
            seed=seed,
            protocol=scale.expand.protocol_digest() if name == "m48x20" else scale.PLAN_SHA,
            expansion=b15["report"],
            scale_teacher=None if extra is None else extra["report"],
            long_stations=len(trained),
            added_sites=admitted,
            years=years,
            updates=1450,
            normalization_years=6,
            total_years=sum(years.values()) * 50,
        ),
    )
    return meta, set(sites), ck, runtime, b15, extra


def test_scale_extra_roster_retains_unadmitted_physical_controls_and_failure():
    proof = scale.extra_proof(extra_summary(), "a" * 64)
    assert list(proof["sites"]) == [f"extra-{i}" for i in range(16)]
    assert proof["sites"]["extra-9"]["group"] == "added"
    assert proof["sites"]["extra-10"]["group"] == "other_control"
    assert proof["sites"]["extra-11"]["group"] == "unavailable"
    for bad in (extra_summary(7), extra_summary()):
        if bad["counts"]["admitted"] == 10:
            bad["rows"][0]["rank"] = 16
        with pytest.raises(ValueError, match="nominal"):
            scale.extra_proof(bad, "a" * 64)


@pytest.mark.parametrize("name", scale.MODELS)
def test_scope_checks_final_capacity_and_actual_24_year_training_windows(name):
    meta, active, ck, ident, b15, extra = synthetic_model(name)
    scale.model_scope(meta, active, ck, name, 43, ident, b15, extra)
    assert sum(n == 24 for n in meta["contract"]["years"].values()) == (20 if name.endswith("20") else 30)
    for altered in (
        meta | {"completed": 1449},
        meta | {"parameters": meta["parameters"] + 1},
        meta | {"starting": {"step": 1450}},
    ):
        with pytest.raises(ValueError, match="C1 matched"):
            scale.model_scope(altered, active, ck, name, 43, ident, b15, extra)
    changed = deepcopy(meta)
    changed["contract"]["years"]["extra-15"] = 24
    with pytest.raises(ValueError, match="training exposure"):
        scale.model_scope(changed, active, ck, name, 43, ident, b15, extra)


def test_fixed_locations_never_repeat_b15_original_and_development(tmp_path):
    for kind in ("original", "validation"):
        with pytest.raises(ValueError, match="already has"):
            scale.location(tmp_path, "m48x20", 43, kind)
    for name in scale.MODELS:
        assert scale.location(tmp_path, name, 43, "extra") == tmp_path / scale.BASE / "eval" / name / "43" / "extra"
    with pytest.raises(ValueError, match="scope"):
        scale.location(tmp_path, "m48x36", 17, "extra")


def test_external_site_is_forward_only_and_keeps_failures(tmp_path, monkeypatch):
    predictions = {"strict": object(), "signed": object()}
    case, target = object(), object()
    proof = {"case": "reference"}
    calls = []

    def evaluate(c, t, p, dest):
        calls.append((c, t, p, dest))
        return {"status": "ok", "reference": "npz"}

    monkeypatch.setattr(scale.long, "evaluate", evaluate)
    spec = dict(group="added", physical_verified=True)
    entry = scale.external_site(lambda: (case, target, proof), spec, predictions, tmp_path / "site")
    assert entry == dict(status="ok", reference="npz", physical=proof, role="added")
    assert calls == [(case, target, predictions, tmp_path / "site")]
    absent = scale.external_site(
        lambda: (None, None, proof),
        {"group": "unavailable", "physical_verified": False},
        predictions,
        tmp_path / "absent",
    )
    assert absent == dict(status="physical_unavailable", physical=proof, role="unavailable")

    def fail_input():
        raise ValueError("bad reference")

    bad = scale.external_site(fail_input, spec, predictions, tmp_path / "bad")
    assert bad["status"] == "input_verification_failed" and "bad reference" in bad["reason"]

    def fail_model(*args):
        raise ValueError("forecast")

    monkeypatch.setattr(scale.long, "evaluate", fail_model)
    bad = scale.external_site(lambda: (case, target, proof), spec, predictions, tmp_path / "bad")
    assert bad["status"] == "evaluation_failed" and bad["physical"] == proof


def test_original_26_slots_and_extra_dispatch_never_call_old_review(tmp_path, monkeypatch):
    meta, active, ck, ident, _, _ = synthetic_model("m96x20")
    model = (tmp_path / "fit", meta, active, ck)
    old_sites = [f"short-{i}" for i in range(4)] + [f"b15-{i}" for i in range(12)]
    refs = dict(
        sites={
            s: dict(rank=i + 1, group="transfer" if i < 4 else "added", physical_verified=True)
            for i, s in enumerate(old_sites)
        },
        seals={"old": "reference"},
    )
    monkeypatch.setattr(scale.times, "references", lambda *args, **kwargs: refs)
    monkeypatch.setattr(scale.capacity, "original_roster", lambda *args: {"old": "roster"})
    monkeypatch.setattr(scale.long, "frozen_references", lambda *args: ({}, {}, {"original": "physical"}))
    fields, sites, context = scale.reference_context(tmp_path, "original", model)
    assert sites == (*scale.long.SITES, *old_sites) and len(sites) == 26
    assert fields["transfer_roster"] == refs["sites"] and fields["physical"] == {"original": "physical"}
    calls = []
    monkeypatch.setattr(scale.cross, "long_site", lambda *args: calls.append(("original", args[1])) or {"status": "ok"})
    monkeypatch.setattr(scale.times, "load_input", lambda *args: calls.append(("b15", args[2])) or (True, True, {}))
    monkeypatch.setattr(scale.long, "evaluate", lambda *args: {"status": "ok"})
    monkeypatch.setattr(scale.times, "evaluate_site", lambda *args: pytest.fail("independent review called"))
    extra = scale.extra_proof(extra_summary(), "b" * 64)
    monkeypatch.setattr(scale, "accepted_extra", lambda *args: extra)
    monkeypatch.setattr(
        modules,
        "bridge_scale_data",
        SimpleNamespace(load_input=lambda *args: calls.append(("extra", args[1])) or (True, True, {})),
        raising=False,
    )
    extra_fields, extra_sites, extra_context = scale.reference_context(tmp_path, "extra", model)
    assert len(extra_sites) == 16 and extra_fields["references"]["scale_reference"] == extra["report"]
    for kind, site, ctx in (
        ("original", scale.long.MAIN[0], context),
        ("original", old_sites[0], context),
        ("extra", extra_sites[0], extra_context),
    ):
        result = scale.predict_site(tmp_path, kind, site, ident, meta["physics"], ctx, {}, tmp_path / site)
        assert result["status"] == "ok"
    assert calls == [("original", scale.long.MAIN[0]), ("b15", old_sites[0]), ("extra", extra_sites[0])]


def test_sealed_validation_identity_rejects_wrong_capacity_or_missing_site(tmp_path, monkeypatch):
    name, seed, kind = "m96x20", 43, "validation"
    meta, active, ck, ident, _, _ = synthetic_model(name)
    model = (tmp_path / "fit", meta, active, ck)
    args = SimpleNamespace(name=name, seed=seed, kind=kind)
    fields = dict(roster={"rows": [{"site": "dev-site"}]}, historical={}, arms=list(scale.dev.ARMS))
    planned = ("dev-site",)
    source = {"source": "synthetic"}
    ids = dict(physics=meta["physics"], backend="cpu", precision="float64")
    record = scale.assessment_record(args, ident, ids, model, fields, source)
    monkeypatch.setattr(scale, "summarize", lambda *args: {"fixture": True})
    record.update(status="complete", sites={"dev-site": {}}, summary={"fixture": True})
    folder = scale.location(tmp_path, name, seed, kind)
    folder.mkdir(parents=True)
    write(folder / "run.json", record)
    digest = sha(folder / "run.json")
    write(folder / "complete.json", scale.seal(record, digest))
    monkeypatch.setattr(scale, "ROOT", tmp_path)
    monkeypatch.setattr(scale, "load_model", lambda *args: model)
    monkeypatch.setattr(scale, "reference_context", lambda *args: (fields, planned, fields["roster"]))
    monkeypatch.setattr(scale, "source_ids", lambda *args: source)
    monkeypatch.setattr(scale, "check_model_unchanged", lambda *args: None)
    result, got = scale.sealed(tmp_path, name, seed, kind, ident)
    assert got == digest and result == record
    for change in ({"variant": "m48"}, {"sites": {}}, {"scale_protocol": "changed"}):
        altered = record | change
        with pytest.raises(ValueError):
            scale.verify_receipt(
                altered, digest, scale.seal(record, digest), name, seed, kind, ident, model, fields, planned, source
            )
