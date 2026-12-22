"""B18 synthetic full failure grid and independently sealed score dependencies."""

import pytest

from research.monthly_coarse_graining import bridge_direction_assess as assess
from research.monthly_coarse_graining import bridge_direction_readback as read
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def failed_tables(seed):
    tables = {name: [] for name in read.TABLES}
    for backend in assess.pair.dev.BACKENDS:
        prefix = dict(objective="rotate", seed=seed, backend=backend)
        for site in (*assess.pair.original.DEVELOPMENT, assess.pair.original.DEV_FAILURE):
            status = "physical_failed" if site == assess.pair.original.DEV_FAILURE else "failed"
            for arm in assess.pair.dev.ARMS:
                tables["attempts"].append(
                    dict(
                        **prefix,
                        domain="development",
                        site=site,
                        arm=arm,
                        status=status,
                        reason="synthetic",
                        last_clock=None,
                    )
                )
            tables["development"].append(dict(**prefix, site=site, status=status))
        for site in assess.pair.long.SITES:
            status = "physical_failed" if site == assess.pair.long.OLD_FAILURE else "failed"
            tables["attempts"].append(
                dict(**prefix, domain="long", site=site, arm="base", status=status, reason="synthetic", last_clock=None)
            )
            tables["endpoints"].append(dict(**prefix, site=site, status=status))
        tables["overview"].append(dict(**prefix, development_n=0))
    tables["work"] = [dict(objective="rotate", seed=seed, stage=k) for k in ("fit", *assess.KINDS)]
    return tables


def sealed(folder, body):
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "run.json", body)
    digest = sha(folder / "run.json")
    write(folder / "complete.json", dict(run=digest))
    return digest


def test_failure_slots_are_retained():
    tables = failed_tables(43)
    counts = dict(validation=0, long=0)
    read.check_tables(tables, 43, counts)
    tables["attempts"][0]["seed"] = 71
    with pytest.raises(ValueError, match="identity"):
        read.check_tables(tables, 43, counts)
    tables["attempts"][0]["seed"] = 43
    tables["attempts"].pop()
    with pytest.raises(ValueError, match="grid"):
        read.check_tables(tables, 43, counts)


def test_readback_rejects_mixed_independent_forecast_checkpoints(tmp_path, monkeypatch):
    seed = 71
    folder = assess.fit_path(tmp_path, seed)
    start = dict(step=1450)
    ck = dict(report=sealed(folder, dict(starting=start)), step=232, weights="rotate", network={})
    joint = dict(report="joint", weights="joint")
    entry = dict(
        objective="rotate",
        fit_objective="joint",
        seed=seed,
        fit=ck,
        fit_path=str(folder.resolve()),
        joint_fit=joint,
        rotation={"teacher": "same"},
        starting=start,
        source={"rotate": "source"},
        network=ck["network"],
        training_protocol=assess.PROTOCOL,
        training_roster={"group": "train"},
        training_windows={"s": 6},
    )
    mixed = False

    def raw(_, path, __):
        item = dict(entry, kind=path.name)
        if mixed and path.name == "long":
            item["rotation"] = {"teacher": "changed"}
        return item, "proof-" + path.name, 0

    monkeypatch.setattr(assess, "readback", raw)
    monkeypatch.setattr(read.scores, "extract", lambda *_: failed_tables(seed))
    tables, proof = read.inspect(tmp_path, seed, {})
    assert len(tables["attempts"]) == 68 and proof["fit"] == ck and proof["joint_fit"] == joint
    assert set(proof["proof"]) == {
        str(folder.resolve()),
        *(str(assess.forecast_path(tmp_path, seed, k).resolve()) for k in assess.KINDS),
    }
    mixed = True
    with pytest.raises(ValueError, match="different"):
        read.inspect(tmp_path, seed, {})


def test_summary_file_seals_and_immutable_rotation(tmp_path, monkeypatch):
    seed, ident = 43, {"backend": "cpu"}
    monkeypatch.setattr(assess, "ROOT", tmp_path)
    source = {"rotate": "digest"}
    monkeypatch.setattr(assess, "source_ids", lambda: source)
    monkeypatch.setattr(read, "source_ids", lambda: source)
    monkeypatch.setattr(assess, "check_unchanged", lambda *_: None)
    fit = assess.fit_path(tmp_path, seed)
    rotation = dict(
        selection="selection",
        teacher="teacher",
        rotated_sites=["s"],
        schedule="schedule",
        original_schedule="original",
        joint="joint",
    )
    meta = dict(runtime=ident, starting={"step": 1450}, contract=dict(years={"s": 6}, **rotation))
    ck = dict(report=sealed(fit, meta), step=232, weights="new", network={})
    joint = dict(report="joint", step=232, weights="joint")
    monkeypatch.setattr(assess, "verified_fit", lambda *_: (fit, meta, set(), ck, joint))
    monkeypatch.setattr(assess, "verify_receipt", lambda *_: None)
    proof = {str(fit.resolve()): ck["report"]}
    for kind in assess.KINDS:
        path = assess.forecast_path(tmp_path, seed, kind)
        proof[str(path.resolve())] = sealed(path, dict(kind=kind, objective="rotate", seed=seed))
    tables = failed_tables(seed)
    out = read.readback_path(tmp_path, seed)
    hashes = read.seed_summary.scale.export(out, {k: v for k, v in tables.items() if v})
    body = dict(
        objective="rotate",
        seed=seed,
        protocol=assess.PROTOCOL,
        scoring_protocol=assess.pair.batch.protocol_digest(),
        source=source,
        runtime=ident,
        fit=ck,
        joint_fit=joint,
        fit_path=str(fit.resolve()),
        starting=meta["starting"],
        rotation=rotation,
        training_windows=meta["contract"]["years"],
        development=list(assess.pair.original.DEVELOPMENT),
        main=list(assess.pair.long.MAIN),
        proof=proof,
        counts={k: len(v) for k, v in tables.items()},
        successful=dict(validation=0, long=0),
    )
    digest = sealed(out, body)
    write(out / "complete.json", dict(run=digest, **hashes))
    actual, evidence = read.load_summary(tmp_path, seed, ident)
    assert len(actual["attempts"]) == 68 and evidence["rotation"] == rotation
    with (out / "attempts.tsv").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="table"):
        read.load_summary(tmp_path, seed, ident)
