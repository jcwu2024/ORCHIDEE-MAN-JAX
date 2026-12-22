import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from research.monthly_coarse_graining import bridge_lag_cost as audit


def build(cpu=1.0):
    return dict(lower={"cpu_s": cpu, "wall_s": 2 * cpu}, compile={"cpu_s": 3 * cpu, "wall_s": 4 * cpu}, temp_bytes=100)


def windows(cpu=1.0):
    return {n: dict(forward=build(cpu), gradient=build(cpu)) for n in audit.WINDOWS}


def synthetic_history():
    years = {f"s{i}": 6 if i < 50 else 24 for i in range(58)}
    rows = []
    for epoch in range(1, 5):
        for i, (site, n) in enumerate(years.items()):
            examples = [dict(key=[site, arm], years=n, stats=[0.0] * 9) for arm in audit.fit.pair.obj.ARMS]
            rows.append(
                dict(
                    epoch=epoch,
                    step=len(rows) + 1,
                    examples=examples,
                    loss=2.0,
                    original=1.0,
                    smooth_B=0.5,
                    smooth_D=0.5,
                    A=0.25,
                    B=0.25,
                    D=0.25,
                    update=0.01,
                    norm=1.5 if i < 2 else 0.5,
                    base_repeat=0.0,
                    cotangent_norm=0.1,
                    cpu_s=1.0,
                    wall_s=1.1,
                    extra_forward={"cpu_s": 0.1},
                )
            )
    return years, rows


def test_epoch_exposure_and_clipping_reuse_original_b10_statistics():
    years, history = synthetic_history()
    r = dict(contract={"years": years, "total_years": 9840}, history=history)
    result = audit.epochs(r, "water", 43)
    assert len(result) == 4
    assert all(v["steps"] == 58 and v["examples"] == 290 and v["years"] == 2460 for v in result)
    assert all(v["short_stations"] == 50 and v["long_stations"] == 8 for v in result)
    assert sum(v["clipped"] for v in result) == 8
    assert sum(v["cpu_s"] for v in result) == 232
    assert sum(v["days"] for v in result) == 9840 * 365
    del history[-1]
    with pytest.raises(ValueError):
        audit.epochs(r, "water", 43)


def control_proof():
    check = dict(
        site="site",
        max_abs=0.0,
        discrete_equal=True,
        injection_norm=1.0,
        inject_update=0.001,
        full_norm=2.0,
        full_update=0.002,
        errors={"daily": 0.0, "gradient": 0.0, "adam": 0.0},
        timing={"cpu_s": 3.0, "wall_s": 4.0},
    )
    return dict(
        control=True,
        builds=windows(),
        original_builds=windows(2.0),
        checks={n: dict(check, site="site" + n) for n in audit.WINDOWS},
        reference={n: {"cpu_s": 5.0, "wall_s": 6.0} for n in audit.WINDOWS},
        segment={
            "builds": {"split": [build(0.5), build(1.0)]},
            "max_abs": 0.0,
            "repeat": 0.0,
            "lag_norm": 1.0,
            "injected_norm": 0.2,
        },
    )


def test_controls_both_windows_and_segment_without_double_counting():
    r = control_proof()
    result = audit.checks(r, "canopy", 71)
    assert [v["years"] for v in result] == [6, 24]
    assert result[0]["error_gradient"] == 0 and result[0]["original_cpu_s"] == 5
    assert result[0]["segment_injected_norm"] == 0.2 and "segment_injected_norm" not in result[1]
    assert all(v["discrete_equal"] and v["full_update"] > 0 for v in result)
    compiled = audit.compilation(r)
    assert compiled["lag_build_cpu_s"] == 16
    assert compiled["control_reference_build_cpu_s"] == 32
    assert compiled["segment_build_cpu_s"] == 6
    missing = dict(r, checks={"6": r["checks"]["6"]})
    with pytest.raises(ValueError):
        audit.checks(missing, "canopy", 71)


def save(path, value):
    path.mkdir(parents=True, exist_ok=True)
    file = path / "run.json"
    file.write_text(json.dumps(value), encoding="utf8")
    return audit.sha(file)


def test_resume_process_costs_use_prefix_history_once():
    with TemporaryDirectory(prefix="bridge-lag-cost-") as temp:
        root = Path(temp)
        first, final = root / "first", root / "final"
        previous = dict(
            completed=1,
            history=[{"step": 1}],
            source="source",
            contract={"schedule": "same"},
            starting="same",
            initial="same",
            cpu=19,
            git="before",
            cpu_s=5.0,
            wall_s=8.0,
            peak_mib=20.0,
            setup_cpu_s=1.0,
            control=False,
            builds=windows(),
        )
        old = save(first, previous)
        record = dict(
            previous,
            completed=2,
            history=[{"step": 1}, {"step": 2}],
            cpu_s=7.0,
            wall_s=9.0,
            peak_mib=30.0,
            resume=dict(folder=str(first), step=1, report=old, cpu_s=5.0, wall_s=8.0),
            git="after",
        )
        digest = save(final, record)
        row = audit.cost.accumulated(record)
        proof = {}
        segments = audit.details(final, record, digest, proof)
        audit.add_process_cost(row, segments)
        assert row["cpu_s"] == 12 and row["wall_s"] == 17 and row["peak_mib"] == 30
        assert row["resumed"] == 1 and row["lag_build_cpu_s"] == row["build_cpu_s"] == 32
        assert row["setup_cpu_s"] == 2 and row["final_entries"] == 1 and row["retained_entries"] == 2
        assert [s["completed"] for s in segments] == [1, 2] and len(proof) == 2
        assert len(record["history"]) == 2
        record["history"][0] = {"step": 999}
        with pytest.raises(ValueError):
            audit.details(final, record, digest, {})


def test_accounting_only_includes_the_four_b17_controls_and_fits(monkeypatch):
    with TemporaryDirectory(prefix="bridge-lag-cost-") as temp:
        root = Path(temp)
        identified = {"backend": "cpu"}
        models, calls = {}, []
        years, history = synthetic_history()
        joint_receipts = {
            seed: save(root / audit.fit.pair.BASE / "fit/joint" / str(seed), {"historical": True})
            for seed in audit.fit.SEEDS
        }
        monkeypatch.setattr(audit.fit, "JOINT", joint_receipts)

        for seed in audit.fit.SEEDS:
            for mode in audit.fit.MODES:
                common = dict(
                    feedback=mode,
                    network={"feedback": mode},
                    runtime=identified,
                    source={"code": "same"},
                    cpu=19,
                    git="git",
                    parameters=43267,
                    starting={"weights": f"base-{seed}"},
                    roster={"group": "train"},
                    arms=list(audit.fit.pair.obj.ARMS),
                    rate=0.0001,
                    batch=5,
                    epochs=4,
                    peak_mib=100.0,
                )
                contract = dict(
                    seed=seed,
                    schedule=f"schedule-{seed}",
                    years=years,
                    inputs="same",
                    coefficients=[1, 1],
                    joint=joint_receipts[seed],
                    total_years=9840,
                    protocol=audit.fit.PLAN_SHA,
                )
                checkpoint = dict(sha=f"initial-{mode}-{seed}", optimizer_sha=f"adam-{mode}-{seed}")
                control = dict(
                    **common,
                    **control_proof(),
                    contract=contract,
                    checkpoints={"0": checkpoint},
                    cpu_s=100.0,
                    wall_s=120.0,
                )
                folder = audit.fit.location(root, "control", mode, seed)
                control_sha = save(folder, control)
                (folder / "complete.json").write_text(json.dumps({"run": control_sha}), encoding="utf8")
                record = dict(
                    **common,
                    control=False,
                    contract=dict(contract, control_report=control_sha),
                    initial=checkpoint,
                    history=history,
                    completed=232,
                    builds=windows(),
                    cpu_s=300.0,
                    wall_s=400.0,
                    checkpoints={"0": checkpoint, "232": dict(sha="final", optimizer_sha="final-adam")},
                )
                folder = audit.fit.location(root, "fit", mode, seed)
                digest = save(folder, record)
                (folder / "complete.json").write_text(json.dumps({"run": digest, "updates": 232}), encoding="utf8")
                models[folder] = record

        def verify_fit(root_, folder):
            calls.append(folder)
            return models[folder]

        monkeypatch.setattr(audit.fit, "verify_fit", verify_fit)
        data, proof, processes = audit.collect(root, identified)
        assert len(calls) == 4 and len(data["runs"]) == 8 and len(data["epochs"]) == 16 and len(data["checks"]) == 8
        assert sum(r["steps"] for r in data["runs"]) == 4 * 232
        assert sum(r["cpu_s"] for r in data["runs"]) == 4 * (100 + 300)
        assert len(processes) == 8 and len(proof) == 10
        assert all(r["phase"] in ("control", "fit") for r in data["runs"])
        # An unrelated B10 historical report is provenance only, not a B17 run.
        assert not any(r["report"] in joint_receipts.values() for r in data["runs"])
        models[calls[0]]["contract"]["control_report"] = "wrong"
        with pytest.raises(ValueError):
            audit.collect(root, identified)
