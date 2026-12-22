"""Synthetic sealed B17 reductions and checkpoint binding."""

from pathlib import Path

import pytest

from research.monthly_coarse_graining import bridge_lag_assess as assess
from research.monthly_coarse_graining import bridge_lag_readback as read
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def failed_tables(mode, seed):
    tables = {k: [] for k in read.TABLES}
    for backend in assess.dev.BACKENDS:
        prefix = dict(objective=mode, seed=seed, backend=backend)
        for site in (*assess.original.DEVELOPMENT, assess.original.DEV_FAILURE):
            status = "physical_failed" if site == assess.original.DEV_FAILURE else "failed"
            for arm in assess.dev.ARMS:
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
        for site in assess.long.SITES:
            status = "physical_failed" if site == assess.long.OLD_FAILURE else "failed"
            tables["attempts"].append(
                dict(**prefix, domain="long", site=site, arm="base", status=status, reason="synthetic", last_clock=None)
            )
            tables["endpoints"].append(dict(**prefix, site=site, status=status))
        tables["overview"].append(dict(**prefix, development_n=0))
    tables["work"] = [dict(objective=mode, seed=seed, stage=stage) for stage in ("fit", *assess.KINDS)]
    return tables


def sealed(folder, report):
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "run.json", report)
    digest = sha(folder / "run.json")
    write(folder / "complete.json", dict(run=digest))
    return digest


def test_nominal_failed_trajectories_are_not_dropped():
    tables = failed_tables("water", 43)
    counts = {"validation": 0, "long": 0}
    read.check_tables(tables, "water", 43, counts)
    tables["attempts"][0]["seed"] = 71
    with pytest.raises(ValueError, match="identity"):
        read.check_tables(tables, "water", 43, counts)
    tables["attempts"][0]["seed"] = 43
    tables["attempts"].pop()
    with pytest.raises(ValueError, match="grid"):
        read.check_tables(tables, "water", 43, counts)


def test_independent_reads_must_use_same_actual_checkpoint(tmp_path, monkeypatch):
    mode, seed, ident = "canopy", 71, {"backend": "cpu"}
    folder = assess.fit_path(tmp_path, mode, seed)
    start = dict(step=1450, weights="old", report="old", network={})
    digest = sealed(folder, dict(starting=start))
    ck = dict(report=digest, step=232, weights="new", network=assess.network(mode, seed))
    joint_ck = dict(report="joint", weights="other", network={})
    entry = dict(
        objective=mode,
        feedback=mode,
        fit_objective="joint",
        seed=seed,
        fit=ck,
        fit_path=str(folder.resolve()),
        joint_fit=joint_ck,
        starting=start,
        source={"lag": "source"},
        network=ck["network"],
        training_protocol=assess.PROTOCOL,
        training_roster={"group": "train"},
        training_windows={"s": 6},
    )

    def raw(_, path, __):
        return dict(entry, kind=Path(path).name), "proof-" + Path(path).name, 0

    monkeypatch.setattr(assess, "readback", raw)
    monkeypatch.setattr(read.scores, "extract", lambda *_: failed_tables(mode, seed))
    tables, proof = read.inspect(tmp_path, mode, seed, ident)
    assert tables["attempts"] and proof["fit"] == ck and proof["joint_fit"] == joint_ck
    assert set(proof["proof"]) == {
        str(folder.resolve()),
        *(str(assess.forecast_path(tmp_path, mode, seed, k).resolve()) for k in assess.KINDS),
    }

    def mismatch(_, path, __):
        prediction, receipt, count = raw(_, path, __)
        if path.name == "long":
            prediction["fit"] = dict(ck, weights="another")
        return prediction, receipt, count

    monkeypatch.setattr(assess, "readback", mismatch)
    with pytest.raises(ValueError, match="different"):
        read.inspect(tmp_path, mode, seed, ident)


def test_summary_dependency_and_tsv_seal(tmp_path, monkeypatch):
    mode, seed, ident = "water", 43, {"backend": "cpu"}
    monkeypatch.setattr(assess, "ROOT", tmp_path)
    source = {"lag": "digest"}
    monkeypatch.setattr(assess, "source_ids", lambda: source)
    monkeypatch.setattr(read, "source_ids", lambda: source)
    monkeypatch.setattr(assess, "check_unchanged", lambda *_: None)
    fit = assess.fit_path(tmp_path, mode, seed)
    meta = dict(runtime=ident, starting={"step": 1450}, contract={"years": {"s": 6}})
    ck = dict(report=sealed(fit, meta), step=232, weights="new", network=assess.network(mode, seed))
    joint_ck = dict(report="joint", step=232, weights="joint")
    inputs = (fit, meta, set(), ck, None, None, joint_ck)
    monkeypatch.setattr(assess, "fit_inputs", lambda *_: inputs)
    monkeypatch.setattr(assess, "verify_receipt", lambda *_: None)
    proof = {str(fit.resolve()): ck["report"]}
    for kind in assess.KINDS:
        path = assess.forecast_path(tmp_path, mode, seed, kind)
        proof[str(path.resolve())] = sealed(
            path, dict(kind=kind, objective=mode, feedback=mode, seed=seed, memory_checked=0)
        )
    tables = failed_tables(mode, seed)
    out = read.readback_path(tmp_path, mode, seed)
    hashes = read.seed_summary.scale.export(out, {k: v for k, v in tables.items() if v})
    report = dict(
        objective=mode,
        feedback=mode,
        seed=seed,
        protocol=assess.PROTOCOL,
        scoring_protocol=assess.batch.protocol_digest(),
        source=source,
        runtime=ident,
        fit=ck,
        joint_fit=joint_ck,
        fit_path=str(fit.resolve()),
        starting=meta["starting"],
        training_windows=meta["contract"]["years"],
        development=list(assess.original.DEVELOPMENT),
        main=list(assess.long.MAIN),
        proof=proof,
        counts={k: len(v) for k, v in tables.items()},
        successful={"validation": 0, "long": 0},
    )
    digest = sealed(out, report)
    write(out / "complete.json", dict(run=digest, **hashes))
    actual, evidence = read.load_summary(tmp_path, mode, seed, ident)
    assert len(actual["attempts"]) == 68 and evidence["fit"] == ck
    with (out / "attempts.tsv").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="table"):
        read.load_summary(tmp_path, mode, seed, ident)
