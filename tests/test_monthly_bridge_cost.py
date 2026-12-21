"""B5 online objective and cost accounting retain exact source denominators."""

import copy

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_cost as cost


def sample(mode, key=("site", "base"), years=6):
    parts = [0.125] * 5 + [0.25] * 10
    original = 0.375
    stats = [2.0, -1.0, 1.0, 2.0, 4.0, 2.0, 1.0, 1e-12, 1.0]
    loss = original
    if mode != "historical":
        extras = [2.0, 4.0, 6.0]
        parts.extend(extras)
        stats.append(original)
        loss += float(np.asarray(extras) @ cost.bridge_objective.COEFFICIENTS[mode])
    timing = dict(cpu_s=1.0, wall_s=1.2)
    return dict(
        key=list(key),
        years=years,
        parts=parts,
        stats=stats,
        loss=loss,
        loading=timing.copy(),
        execution=timing.copy(),
        transfer=timing.copy(),
    )


def row(mode, norm=1.2, update=0.05, epoch=1, step=1, keys=(("site", "base"), ("site", "vc90")), years=None):
    entries = [sample(mode, k, years[k[0]] if years is not None else 6) for k in keys]
    return dict(
        epoch=epoch,
        step=step,
        examples=entries,
        loss=float(np.mean([x["loss"] for x in entries])),
        norm=norm,
        update=update,
        cpu_s=7.0,
        wall_s=8.0,
    )


@pytest.mark.parametrize(
    ("mode", "addition"), (("historical", 0.0), ("control", 0.0), ("water", 0.3), ("humidity", 0.6), ("both", 0.9))
)
def test_online_loss_decomposition_and_weights(mode, addition):
    result = cost.reduce_entries([row(mode, norm=1.0), row(mode, norm=2.0, update=0.15)], mode)
    assert result["original_loss"] == pytest.approx(0.375)
    assert result["carbon"] == pytest.approx(0.125)
    assert result["auxiliary"] == pytest.approx(0.25)
    assert result["weighted_extra"] == pytest.approx(addition)
    assert result["actual_loss"] == pytest.approx(0.375 + addition)
    assert result["updates"] == 2 and result["examples"] == 4 and result["years"] == 24
    assert result["clip_fraction"] == 0.5 and result["clipped"] == 1
    assert result["mean_update"] == pytest.approx(0.1)
    assert result["max_update"] == 0.15 and result["max_norm"] == 2
    assert result["checked_examples"] == 4 and result["invalid_examples"] == 0
    assert result["zero_days"] == 16 and result["negative"] == 4
    assert result["support_duration"] == (None if mode == "historical" else 2.0)
    assert result["water_loss"] == (None if mode == "historical" else 3.0)


def test_reject_bad_loss_nonfinite_values_and_live_carbon():
    a = row("water")
    a["examples"][0]["loss"] += 1
    with pytest.raises(ValueError):
        cost.reduce_entries([a], "water")
    a = row("both")
    a["examples"][0]["parts"][-1] = float("nan")
    with pytest.raises(ValueError):
        cost.reduce_entries([a], "both")
    a = row("historical")
    a["examples"][0]["stats"][7] = 0.01
    with pytest.raises(ValueError):
        cost.reduce_entries([a], "historical")
    a = row("control", update=float("inf"))
    with pytest.raises(ValueError):
        cost.reduce_entries([a], "control")


def test_control_is_only_a_partial_epoch_and_keeps_exact_prefix():
    names = [f"mock{i}" for i in range(58)]
    years = {s: 24 if i < 8 else 6 for i, s in enumerate(names)}
    course = cost.batch_parents.schedule(names, 43, 10)[:5]
    rows = [row("control", epoch=e, step=i, keys=k, years=years) for i, (e, k) in enumerate(course, 1)]
    contract = dict(
        years=years,
        seed=43,
        updates=5,
        schedule=cost.batch_parents.digest(course),
        total_years=sum(years[k[0]] for _, keys in course for k in keys),
    )
    meta = dict(
        task="expanded",
        variant="m48",
        mode="extended",
        network=dict(seed=43, width=24, memory=48),
        parameters=34512,
        offset=0,
        batch=2,
        epochs=10,
        rate=0.00025,
        completed=5,
        history=rows,
        components=list(cost.TERMS + cost.EXTRA),
        contract=contract,
        cpu_s=50,
        wall_s=60,
        peak_mib=10,
    )
    total, epochs = cost.summarize(meta, "control", 43)
    assert (total["updates"], total["examples"]) == (5, 10)
    assert len(epochs) == 1 and epochs[0]["epoch"] == 1 and epochs[0]["complete_epoch"] is False
    wrong = copy.deepcopy(meta)
    wrong["history"][0]["examples"].reverse()
    with pytest.raises(ValueError, match="order"):
        cost.summarize(wrong, "control", 43)


def test_categories_keep_new_total_separate():
    def fit(category, objective, seconds):
        return dict(
            category=category,
            objective=objective,
            updates=5,
            examples=10,
            years=12,
            clipped=2,
            prefix_processes=0,
            training_cpu_s=seconds,
            training_wall_s=seconds,
            core_hours=seconds / 3600,
            build_cpu_s=1,
            build_wall_s=1,
            setup_cpu_s=1,
            training_peak_mib=3,
        )

    rows = cost.totals(
        [
            fit("historical", "historical", 900),
            fit("control", "control", 10),
            fit("new", "water", 20),
            fit("new", "both", 30),
        ]
    )
    aggregate = next(r for r in rows if r["objective"] == "all_selected")
    assert aggregate["fits"] == 2 and aggregate["training_cpu_s"] == 50
    assert next(r for r in rows if r["category"] == "historical")["training_cpu_s"] == 900


def test_control_proof_counts_are_explicit():
    record = dict(
        comparison=dict(
            rows=[dict(count=53, max_abs=0.0)] * 5,
            checkpoints={str(s): dict(count=100, max_abs=0.0) for s in (0, 1, 5)},
        )
    )
    keys = cost.control_fields(record)
    assert keys["control_values"] == 265 and keys["control_state_values"] == 300
    assert keys["control_max_abs"] == keys["control_state_max_abs"] == 0.0
    assert all(v is None for v in cost.control_fields({}).values())


def test_resumed_costs_count_each_sealed_history_prefix_once(tmp_path):
    prefix, current = tmp_path / "prefix", tmp_path / "current"
    prefix.mkdir()
    current.mkdir()

    def process(history, seconds):
        return dict(
            objective="water",
            mode="extended",
            source={"code": "digest"},
            contract={"seed": 43},
            starting={"report": "pre"},
            offset=0,
            completed=len(history),
            history=history,
            cpu_s=seconds,
            wall_s=2 * seconds,
            peak_mib=3,
            setup_cpu_s=0.5,
            cpu=20,
            git="version",
            builds={
                str(n): {"build": {"lower": dict(cpu_s=1, wall_s=2), "compile": dict(cpu_s=1, wall_s=2)}}
                for n in (6, 24)
            },
        )

    old = process([{"step": 1}], 5)
    cost.write(prefix / "run.json", old)
    old_digest = cost.replay.file_sha(prefix / "run.json")
    new = process([{"step": 1}, {"step": 2}], 7)
    new["resume"] = dict(folder=str(prefix), step=1, report=old_digest, cpu_s=5, wall_s=10)
    cost.write(current / "run.json", new)
    proof = {}
    bill, rows = cost.process_rows(new, current, tmp_path, proof)
    assert bill["training_cpu_s"] == 12 and bill["training_wall_s"] == 24
    assert bill["prefix_processes"] == 1 and bill["prefix_cpu_s"] == 5
    assert bill["build_cpu_s"] == 8 and bill["setup_cpu_s"] == 1
    assert [r["prefix"] for r in rows] == [True, False]
    assert proof[str(prefix)] == old_digest

    wrong = copy.deepcopy(new)
    wrong["resume"]["cpu_s"] = 6
    with pytest.raises(ValueError, match="resumed process"):
        cost.process_rows(wrong, current, tmp_path, {})
