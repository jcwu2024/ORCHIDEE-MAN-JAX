"""Synthetic trial exposure, LAI losses, shared controls and resume cost ledger."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_trial_cost as cost


def training(group, mode, seed=43):
    nlong, epoch_years = cost.expected_years(group)
    years = {f"s{i}": 24 if i < nlong else 6 for i in range(58)}
    rotated = list(years)[nlong : nlong + 30] if group == "enrich" else []
    history = []
    for epoch in range(1, 5):
        for i, (site, duration) in enumerate(years.items()):
            part = [0.2] * 5 + [0.4] * 10
            r = dict(
                epoch=epoch,
                step=(epoch - 1) * 58 + i + 1,
                examples=[dict(key=[site, a], years=duration, stats=[0.0] * 9, parts=part.copy()) for a in cost.ARMS],
                loss=0.6 if mode == "grouped20" else 0.9,
                original=0.6,
                smooth_B=0.1,
                smooth_D=0.2,
                A=float(i),
                B=0.3,
                D=0.2,
                norm=0.5 if i < 10 else 1.5,
                update=0.01,
                base_repeat=0.0,
                cotangent_norm=0.3,
                cpu_s=1.0,
                wall_s=2.0,
                extra_forward=dict(cpu_s=0.1, wall_s=0.2),
            )
            if group == "enrich":
                high = site in rotated and (rotated.index(site) + epoch - 1) % 2 == 0
                r["factor"] = 1.2 if high else 1.0
                r["co2"] = dict(actual=[320 * r["factor"]] * duration)
            if group == "leaf":
                level, response = [0.2] * 5, [0.0] + [0.1] * 4
                weights = cost.LEAF_WEIGHTS[mode]
                added = weights[0] * 0.2 + weights[1] * 0.1
                wrong = int(365 * duration * (0.1 if duration == 6 else 0.5))
                r["leaf"] = dict(
                    mode=mode,
                    level=level,
                    response=response,
                    wrong_days=[wrong] * 5,
                    lai_mae=[0.1] * 5,
                    added=added,
                    objective_value=r["loss"] + added,
                    adjoint_norm=0.2 if weights[1] else 0.0,
                    checks={k: 0.0 for k in ("level", "response", "adjoint", "objective", "dawn")},
                )
            history.append(r)
    contract = dict(seed=seed, years=years, total_years=epoch_years * 4, rotated_sites=rotated)
    if group == "leaf":
        contract["leaf_weights"] = list(cost.LEAF_WEIGHTS[mode])
    return dict(history=history, contract=contract, completed=232)


def test_epoch_counts_combined_twenty_long_and_original_components():
    record = training("combined", "grouped20")
    rows = cost.epochs(record, "combined", "grouped20", 43)
    assert len(rows) == 4
    assert sum(r["years"] for r in rows) == 14160
    for r in rows:
        assert r["steps"] == 58 and r["examples"] == 290
        assert r["years"] == 3540 and r["days"] == 3540 * 365
        assert r["long_stations"] == 20 and r["short_stations"] == 38
        assert r["long_arm_years"] == 2400 and r["short_arm_years"] == 1140
        assert r["base_examples"] == 58 and r["base_years"] == 708
        assert r["clipped"] == 48 and r["grad_median"] == 1.5
        assert r["total_objective"] == pytest.approx(0.6)
        assert r["native_carbon_loss"] == pytest.approx(0.2)
        assert r["native_boundary_loss"] == pytest.approx(0.4)
        assert r["smooth_B"] == pytest.approx(0.1)
    record["history"][1]["examples"][0]["key"][0] = "s0"
    with pytest.raises(ValueError, match="matched epoch"):
        cost.epochs(record, "combined", "grouped20", 43)


def test_enrich_co2_exposure_budget_and_alternation():
    record = training("enrich", "enrich")
    rows = cost.epochs(record, "enrich", "enrich", 43)
    assert sum(r["years"] for r in rows) == 9840
    assert sum(r["enriched_stations"] for r in rows) == 60
    assert sum(r["enriched_arm_years"] for r in rows) == 1800
    assert all(r["enriched_examples"] == 75 and r["ordinary_examples"] == 215 for r in rows)
    assert rows[0]["enriched_co2_min"] == pytest.approx(384.0)
    index = 8 + 58
    record["history"][index]["factor"] = 1.2
    with pytest.raises(ValueError, match="alternating"):
        cost.epochs(record, "enrich", "enrich", 43)


@pytest.mark.parametrize("mode,added", [("leaf", 0.2), ("leaf_pair", 0.3)])
def test_leaf_objective_preserves_b10_loss_and_wrong_layer_denominators(mode, added):
    record = training("leaf", mode)
    row = cost.epochs(record, "leaf", mode, 43)[0]
    assert row["loss"] == row["b10_objective"] == pytest.approx(0.9)
    assert row["total_objective"] == pytest.approx(0.9 + added)
    assert row["leaf_added"] == pytest.approx(added)
    assert row["leaf_level"] == pytest.approx(0.2)
    assert row["leaf_response"] == pytest.approx(0.1)
    assert row["wrong_layer_rate"] == pytest.approx((50 * int(2190 * 0.1) / 2190 + 8 * 0.5) / 58)
    assert row["wrong_layer_rate_arm_day_weighted"] > row["wrong_layer_rate"]
    record["history"][0]["leaf"]["objective_value"] = 0.9
    with pytest.raises(ValueError, match="objective identity"):
        cost.epochs(record, "leaf", mode, 43)


def build():
    return dict(lower=dict(cpu_s=1.0, wall_s=2.0), compile=dict(cpu_s=1.0, wall_s=2.0), temp_bytes=10)


def builds():
    return {n: dict(forward=build(), gradient=build()) for n in ("6", "24")}


def sealed_json(path, value, **seal):
    path.mkdir(parents=True, exist_ok=True)
    cost.write(path / "run.json", value)
    stamp = cost.sha(path / "run.json")
    cost.write(path / "complete.json", dict(run=stamp, **seal))
    return stamp


def test_combined_shared_controls_counted_once_and_serial_builds(tmp_path):
    root = tmp_path
    base = cost.BASE / "combined"
    plan = root / "protocol.md"
    plan.write_bytes(b"synthetic plan")
    policy = cost.sha(plan)
    module = SimpleNamespace(
        BASE=base,
        PLAN=plan,
        PLAN_SHA=policy,
        SOURCES=("bridge_trial_cost",),
        pair=SimpleNamespace(BASE=Path("pair")),
        location=lambda root, name, seed: Path(root) / base / name / str(seed),
        verify_fit=lambda root, folder: cost.read_json(folder / "run.json"),
    )
    source = cost.scripts(module.SOURCES)
    for seed in cost.SEEDS:
        parent = Path("parent") / str(seed)
        parent_sha = sealed_json(root / parent, {"source": "synthetic parent"})
        references = {"expand": parent_sha}
        for mode in ("joint", "grouped"):
            references[mode] = sealed_json(root / module.pair.BASE / "fit" / mode / str(seed), {"mode": mode})
        initial = dict(sha="initial", optimizer_sha="adam")
        starting = dict(folder=parent.as_posix(), report=parent_sha, weights="parent weights")
        common = dict(
            source=source,
            physics="synthetic",
            runtime="cpu",
            initial=initial,
            starting=starting,
            network={"memory": 48},
            roster={"group": "train"},
            arms=list(cost.ARMS),
            rate=0.0001,
            batch=5,
            epochs=4,
            parameters=34512,
            cpu=21,
            git="synthetic",
            builds=builds(),
            sources_checked={"release": references},
            peak_mib=80.0,
            peak_private_mib=90.0,
            setup_cpu_s=1.0,
        )
        years = training("combined", "joint20", seed)["contract"]["years"]
        contract = dict(
            seed=seed,
            years=years,
            inputs="synthetic",
            schedule="schedule",
            protocol=policy,
            updates=232,
            total_years=14160,
        )
        checks = {
            name: dict(
                site=site,
                years=duration,
                grouped=dict(cpu_s=1.0, wall_s=1.0),
                joint=dict(cpu_s=2.0, wall_s=2.0),
                arms=[dict(daily=0.0, loss=0.0, parts=0.0, stats=0.0, gradient=0.0, cpu_s=0.25) for _ in cost.ARMS],
                gradient=0.0,
                adam=0.0,
                original_norm=1.0,
                joint_norm=1.2,
                cotangent_norm=0.3,
                base_repeat=0.0,
                paired_errors=dict(A=0.0, B=0.0, D=0.0),
                build=build(),
            )
            for name, site, duration in (("short", "s20", 6), ("original", "s0", 24), ("added", "s8", 24))
        }
        control = dict(
            common,
            control=True,
            phase="control",
            checks=checks,
            checkpoints={},
            cpu_s=20.0,
            wall_s=21.0,
            contract=dict(
                contract, control=True, phase="control", objective="joint", coefficients=[1, 1], control_report=None
            ),
        )
        control_stamp = sealed_json(module.location(root, "control", seed), control)
        for mode, objective, coefficients in (("joint20", "joint", [1, 1]), ("grouped20", "grouped", [0, 0])):
            folder = module.location(root, mode, seed)
            folder.mkdir(parents=True)
            (folder / "final.npz").write_bytes(b"synthetic weights")
            (folder / "optimizer.npz").write_bytes(b"synthetic optimizer")
            final = dict(
                file="final.npz",
                optimizer="optimizer.npz",
                sha=cost.sha(folder / "final.npz"),
                optimizer_sha=cost.sha(folder / "optimizer.npz"),
            )
            record = training("combined", mode, seed)
            record.update(common)
            record.update(
                control=False,
                phase=mode,
                cpu_s=300.0,
                wall_s=450.0,
                checkpoints={"0": initial, "232": final},
                contract=dict(
                    contract,
                    control=False,
                    phase=mode,
                    objective=objective,
                    coefficients=coefficients,
                    control_report=control_stamp,
                ),
            )
            cost.write(folder / "run.json", record)
            cost.write(folder / "complete.json", dict(run=cost.sha(folder / "run.json"), updates=232))
    tables, proof = cost.collect(root, "cpu", "combined", module)
    assert len(tables["runs"]) == len(tables["processes"]) == 6
    assert len(tables["epochs"]) == 16 and len(tables["checks"]) == 6
    controls = [r for r in tables["runs"] if r["phase"] == "control"]
    assert len(controls) == 2
    assert all(r["reference_build_cpu_s"] == 6 and r["build_cpu_s"] == 14 for r in controls)
    assert all(r["final_weights"] is None and r["days"] == 0 for r in controls)
    assert all(not r["chargeable"] for r in tables["checks"])
    total = cost.totals(tables["runs"])
    assert total["known_cpu_s"] == 1240 and total["control"]["cpu_s"] == 40
    assert total["fit"]["arm_years"] == 4 * 14160
    assert all(cost.sha(Path(p)) == digest for p, digest in proof.items())


def test_leaf_shared_control_identity_and_missing_private_memory():
    before = dict(
        years={"s": 6},
        inputs="inputs",
        schedule="schedule",
        protocol="leaf protocol",
        control_report="control",
        total_years=9840,
        updates=232,
        coefficients=[1, 1],
        joint="joint",
        leaf_mode="leaf",
        leaf_weights=[1, 0],
        control=False,
    )
    model = dict(
        runtime="cpu",
        source="src",
        physics="p",
        network={"seed": 43},
        starting="start",
        initial=dict(sha="weights", optimizer_sha="adam"),
        contract=before,
        control=False,
    )
    control = dict(
        model,
        control=True,
        contract=dict(before, control=True, control_report=None, leaf_mode="control", leaf_weights=[0, 0]),
        checkpoints={"0": model["initial"]},
    )
    cost.control_identity(control, model, "leaf", "leaf protocol", "cpu")
    with pytest.raises(ValueError):
        cost.control_identity(dict(control, starting="wrong"), model, "leaf", "leaf protocol", "cpu")


def test_resumed_cost_uses_retained_processes_but_does_not_repeat_updates(tmp_path):
    folder, previous_folder = tmp_path / "fit", tmp_path / "partial"
    folder.mkdir()
    previous_folder.mkdir()
    record = training("combined", "joint20")
    record.update(
        source={"synthetic": "source"},
        starting={"report": "start", "weights": "weights"},
        initial={"sha": "initial", "optimizer_sha": "initial-adam"},
        cpu=21,
        git="synthetic",
        parameters=34512,
        cpu_s=200.0,
        wall_s=220.0,
        peak_mib=90.0,
        peak_private_mib=110.0,
        setup_cpu_s=2.0,
        builds=builds(),
    )
    record["contract"].update(protocol="synthetic", schedule="schedule")
    (folder / "last.npz").write_bytes(b"weights")
    (folder / "adam.npz").write_bytes(b"optimizer")
    record["checkpoints"] = {
        "0": record["initial"],
        "232": dict(
            file="last.npz",
            optimizer="adam.npz",
            sha=cost.sha(folder / "last.npz"),
            optimizer_sha=cost.sha(folder / "adam.npz"),
        ),
    }
    previous = dict(
        record,
        completed=58,
        history=record["history"][:58],
        cpu_s=70.0,
        wall_s=78.0,
        peak_private_mib=125.0,
        peak_mib=100.0,
    )
    cost.write(previous_folder / "run.json", previous)
    (previous_folder / "retained-checkpoint").write_bytes(b"prefix")
    record["resume"] = dict(
        folder=str(previous_folder.resolve()),
        report=cost.sha(previous_folder / "run.json"),
        step=58,
        cpu_s=70.0,
        wall_s=78.0,
    )
    cost.write(folder / "run.json", record)
    stamp = cost.sha(folder / "run.json")
    cost.write(folder / "complete.json", dict(run=stamp, updates=232))
    rows, proof = dict(runs=[], epochs=[], processes=[]), {}
    cost.add_run(rows, proof, folder, record, stamp, "fit", "combined", "joint20", 43, "control")
    result = rows["runs"][0]
    assert result["cpu_s"] == 270 and result["wall_s"] == 298 and result["resumed"] == 1
    assert result["updates_cpu_s"] == 232 and result["steps"] == 232 and result["years"] == 14160
    assert result["peak_mib"] == 100 and result["peak_private_mib"] == 125
    assert result["build_cpu_s"] == 16
    assert len(rows["processes"]) == 2 and [r["completed"] for r in rows["processes"]] == [58, 232]
    assert result["retained_entries"] == sum(r["entries"] for r in rows["processes"])
