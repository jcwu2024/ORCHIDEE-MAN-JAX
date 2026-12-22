"""Synthetic B27 exposure, separate control receipts, and resumed process costs."""

from pathlib import Path

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_coverage_cost as cost

fit = cost.fit
ORIGINAL = [f"site{i:02d}" for i in range(20, 58)]
SELECTED = [s for i, s in enumerate(ORIGINAL) if i % 3 != 2][:24]


def concentration(years, factor, *, full=False):
    ordinary = [310.0 + i for i in range(years)]
    actual = [a * factor for a in ordinary]

    def receipt(values):
        return fit.high.teacher.array_receipt(np.repeat(values, 365 * 48).reshape(-1, 48)) if full else values

    return dict(
        factor=factor,
        original=ordinary,
        actual=actual,
        physical=receipt(actual),
        network=receipt(actual),
        original_air=receipt(ordinary),
        other_operands_equal=True,
    )


def training(mode, seed=43):
    nlong = 8 if mode == "high8" else 20
    years = {f"site{i:02d}": 24 if i < nlong else 6 for i in range(58)}
    tasks = fit.pair.obj.schedule(years, seed)
    history, plan = [], []
    for step, (epoch, keys) in enumerate(tasks, 1):
        site = keys[0][0]
        factor = 1.0
        if site in SELECTED and (ORIGINAL.index(site) + epoch - 1) % 2 == 0:
            factor = 1.1 if mode == "blend20" and (epoch - 1) // 2 == SELECTED.index(site) % 2 else 1.2
        plan.append((epoch, site, factor))
        history.append(
            dict(
                step=step,
                epoch=epoch,
                factor=factor,
                co2=concentration(years[site], factor),
                examples=[
                    dict(key=list(k), years=years[site], parts=[0.2] * 5 + [0.4] * 10, stats=[0.0] * 9) for k in keys
                ],
                loss=0.9,
                original=0.6,
                smooth_B=0.1,
                smooth_D=0.2,
                A=0.1,
                B=0.3,
                D=0.2,
                norm=1.2 if step % 2 else 0.5,
                update=0.01,
                base_repeat=0.0,
                cotangent_norm=0.3,
                cpu_s=1.0,
                wall_s=2.0,
                extra_forward=dict(cpu_s=0.1, wall_s=0.2),
            )
        )
    c = dict(
        seed=seed,
        years=years,
        total_years=9840 if nlong == 8 else 14160,
        updates=232,
        rotated_sites=SELECTED,
        schedule=fit.pair.parents.digest(tasks),
        exposure=fit.pair.parents.digest(plan),
    )
    return dict(history=history, contract=c, completed=232)


@pytest.mark.parametrize("seed", cost.SEEDS)
@pytest.mark.parametrize(
    "mode,high,middle,arm_years", [("high8", 48, 0, 9840), ("high20", 48, 0, 14160), ("blend20", 24, 24, 14160)]
)
def test_exposure(mode, high, middle, arm_years, seed):
    model = training(mode, seed)
    epochs = cost.exposure_epochs(model, mode, seed, ORIGINAL, SELECTED)
    assert len(epochs) == 4
    assert sum(r["years"] for r in epochs) == arm_years
    assert sum(r["high_stations"] for r in epochs) == high
    assert sum(r["middle_stations"] for r in epochs) == middle
    assert sum(r["ordinary_stations"] for r in epochs) == 184
    assert sum(r["high_arm_years"] for r in epochs) == 30 * high
    assert sum(r["middle_arm_years"] for r in epochs) == 30 * middle
    assert sum(r["clipped"] for r in epochs) == 116
    assert all(r["native_carbon_loss"] == pytest.approx(0.2) for r in epochs)
    assert all(r["native_boundary_loss"] == pytest.approx(0.4) for r in epochs)
    assert all(r["base_examples"] == 58 and r["examples"] == 290 for r in epochs)
    first = next(r for r in model["history"] if r["factor"] != 1.0)
    first["factor"] = 1.0
    with pytest.raises(ValueError, match="changed concentration"):
        cost.exposure_epochs(model, mode, seed, ORIGINAL, SELECTED)


def test_wrong_duration_and_original_parity():
    model = training("blend20")
    model["history"][0]["examples"][0]["years"] = 800
    with pytest.raises(ValueError, match="matched epoch"):
        cost.exposure_epochs(model, "blend20", 43, ORIGINAL, SELECTED)
    model = training("blend20")
    original = ORIGINAL.copy()
    original[0], original[1] = original[1], original[0]
    with pytest.raises(ValueError, match="fixed 58-site"):
        cost.exposure_epochs(model, "blend20", 43, original, SELECTED)


def controls(model):
    c = model["contract"]
    rows = {}
    for name, (site, factor) in fit.checks(model).items():
        years = c["years"][site]
        rows[name] = dict(
            site=site,
            years=years,
            keys=[[site, a] for a in fit.SLOTS],
            factor=factor,
            co2=concentration(years, factor, full=True),
            type="ordinary" if factor == 1.0 else "repeat",
            max_abs=0.0,
            discrete_equal=True,
            errors={k: 0.0 for k in fit.oracle.FIELDS},
            norm=1.2,
            update=0.01,
            cotangent_norm=0.2,
            base_repeat=0.0,
            reference=dict(cpu_s=1.0, wall_s=2.0),
            execution=dict(cpu_s=1.0, wall_s=2.0),
        )
    return rows


def build():
    return dict(lower=dict(cpu_s=1.0, wall_s=2.0), compile=dict(cpu_s=2.0, wall_s=3.0), temp_bytes=10)


def checkpoint(path, name, material):
    path.mkdir(parents=True, exist_ok=True)
    p, opt = path / f"weights_{name}", path / f"adam_{name}"
    p.write_text(material, encoding="utf8")
    opt.write_text(material + "adam", encoding="utf8")
    return dict(file=p.name, sha=cost.sha(p), optimizer=opt.name, optimizer_sha=cost.sha(opt))


def seal(path, record, *, control=False, complete=True):
    cost.write(path / "run.json", record)
    stamp = cost.sha(path / "run.json")
    if complete:
        value = dict(run=stamp) if control else dict(run=stamp, updates=record["completed"])
        cost.write(path / "complete.json", value)
    return stamp


def receipt(path, record, **fields):
    path.mkdir(parents=True, exist_ok=True)
    cost.write(path / "run.json", record)
    stamp = cost.sha(path / "run.json")
    cost.write(path / "complete.json", dict(run=stamp, **fields))
    return stamp


def teacher_receipts(path, selection, n):
    path.mkdir(parents=True, exist_ok=True)
    cost.write(path / "contract.json", dict(selection=selection, sites=n))
    contract = cost.sha(path / "contract.json")
    teacher = receipt(path, dict(contract=contract, selection=selection, sites=list(range(n))), sites=n)
    check = receipt(
        path / "verification/attempt-0001", dict(teacher=teacher, contract=contract, selection=selection), sites=n
    )
    return dict(selection=selection, teacher=teacher, verification=check)


def test_prior_controls_and_teachers_are_authenticated_without_charging(tmp_path):
    from research.monthly_coarse_graining import bridge_coverage_reference as middle

    root, seed = tmp_path, 43
    selection = receipt(
        root / fit.high.teacher.plan.BASE / "selection", dict(fit=ORIGINAL), new=46, diagnostic=8, fit=38
    )
    refs = teacher_receipts(fit.high.teacher.folder_of(root), selection, 58)
    intermediate = teacher_receipts(middle.folder_of(root), selection, 24)
    baseline = {}
    for m in ("joint", "grouped"):
        baseline[m] = receipt(root / fit.pair.BASE / "fit" / m / str(seed), dict(mode=m), updates=232)
    starts = []
    for name in ("historical", "expand"):
        path = root / name
        ck = checkpoint(path, 1450, name)
        parent = receipt(path, dict(completed=1450, checkpoints={"1450": ck}), updates=1450)
        starts.append(dict(folder=name, report=parent, weights=ck["sha"], step=1450))
    old = fit.high.location(root, "control", seed)
    old_ck = checkpoint(old, 0, "old control")
    b23 = receipt(
        old,
        dict(
            control=True,
            contract=dict(**refs, seed=seed, protocol=fit.high.PLAN_SHA, schedule="schedule", rotated_sites=ORIGINAL),
            runtime="cpu",
            source=cost.scripts(fit.high.SOURCES),
            starting=starts[0],
            checkpoints={"0": old_ck},
        ),
    )
    checked = dict(release=baseline)
    b25 = receipt(
        fit.expanded.location(root, "control", seed),
        dict(
            control=True,
            contract=dict(protocol=fit.expanded.PLAN_SHA, seed=seed),
            starting=starts[1],
            runtime="cpu",
            source=cost.scripts(fit.expanded.SOURCES),
            sources_checked=checked,
        ),
    )
    proof = {}
    for mode in fit.MODES:
        short = mode == "high8"
        model = dict(
            runtime="cpu",
            starting=starts[0 if short else 1],
            sources_checked=checked,
            contract=dict(
                **refs,
                b23_control=b23,
                prior_control=b23 if short else b25,
                schedule="schedule",
                intermediate=intermediate if mode == "blend20" else None,
                joint=baseline["joint"],
                seed=seed,
            ),
        )
        assert cost.bind_prior(root, model, mode, seed, proof) == ORIGINAL
    assert all(cost.sha(Path(p)) == digest for p, digest in proof.items())
    assert proof[str((old / "run.json").resolve())] == b23
    assert proof[str((middle.folder_of(root) / "run.json").resolve())] == intermediate["teacher"]
    model["contract"]["prior_control"] = b23
    with pytest.raises(ValueError):
        cost.bind_prior(root, model, "blend20", seed, {})


def test_separate_controls_and_retained_process_accounting(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "sites", lambda: SELECTED)
    monkeypatch.setattr(fit, "verify_fit", lambda root, path: cost.read_json(path / "run.json"))
    monkeypatch.setattr(cost, "bind_prior", lambda root, record, mode, seed, proof: ORIGINAL)
    root = Path(tmp_path)
    for seed in cost.SEEDS:
        for mode in fit.MODES:
            model = training(mode, seed)
            path = fit.location(root, mode, seed)
            control_path = fit.location(root, mode, seed, True)
            material = f"{seed}-{mode == 'high8'}"
            ck = checkpoint(path, 0, material)
            control_ck = checkpoint(control_path, 0, material)
            final = checkpoint(path, 232, f"{seed}-{mode}-final")
            start = dict(report=f"pretrain-{material}", weights=ck["sha"])
            files = (*fit.SOURCES, "bridge_coverage_reference") if mode == "blend20" else fit.SOURCES
            sources = cost.scripts(files)
            samples = dict(original="site00", added="site08")
            spec = dict(
                starting=start,
                initial={k: ck[k] for k in ("sha", "optimizer_sha")},
                source=sources,
                runtime="cpu",
                physics="synthetic",
                network="M48",
                roster="training",
                sources_checked=dict(samples=samples),
                phase=mode,
                rotation=mode,
                control=False,
                arms=list(fit.SLOTS),
                rate=0.0001,
                batch=5,
                epochs=4,
                git="synthetic",
                parameters=34512,
                cpu=21,
                builds={n: dict(forward=build(), gradient=build()) for n in ("6", "24")},
                peak_mib=80.0,
                peak_private_mib=90.0,
                setup_cpu_s=2.0,
            )
            model.update(spec)
            c = model["contract"]
            c.update(
                control=False,
                control_report=None,
                b23_control=f"b23-{seed}",
                prior_control=f"prior-{material}",
                protocol=fit.PLAN_SHA,
                selection="selection",
                teacher=fit.TEACHER,
                verification=fit.VERIFIED,
                intermediate=dict(all_admitted=True) if mode == "blend20" else None,
                coefficients=[1, 1],
                reference=start["report"],
                inputs="inputs",
                normalization_years=6,
            )
            control = dict(
                spec,
                control=True,
                contract=dict(c, control=True),
                checkpoints={"0": control_ck},
                checks=controls(model),
                cpu_s=40.0,
                wall_s=60.0,
            )
            control_stamp = seal(control_path, control, control=True)
            model.update(checkpoints={"0": ck, "232": final}, cpu_s=300.0, wall_s=400.0)
            c["control_report"] = control_stamp
            if mode == "blend20" and seed == 43:
                prior_path = root / "interrupted"
                prior_ck = checkpoint(prior_path, 0, material)
                prior = dict(
                    model,
                    checkpoints={"0": prior_ck},
                    completed=12,
                    history=model["history"][:12],
                    cpu_s=40.0,
                    wall_s=60.0,
                )
                prior_stamp = seal(prior_path, prior, complete=False)
                model.update(
                    cpu_s=260.0,
                    wall_s=340.0,
                    resume=dict(folder=str(prior_path), report=prior_stamp, step=12, cpu_s=40.0, wall_s=60.0),
                )
            seal(path, model)
    tables, proof = cost.collect(root, "cpu")
    assert len(tables["runs"]) == 12
    assert len(tables["checks"]) == len(tables["epochs"]) == 24
    assert len(tables["processes"]) == 13
    assert all(not r["chargeable"] for r in tables["checks"])
    assert all(r["factor"] in (1.0, 1.1, 1.2) for r in tables["checks"])
    assert sum(r["factor"] == 1.1 for r in tables["checks"]) == 2
    assert all(cost.sha(Path(p)) == digest for p, digest in proof.items())
    totals = cost.trial.totals(tables["runs"])
    assert totals["control"]["cpu_s"] == 240
    assert totals["fit"]["cpu_s"] == 1800
    assert totals["fit"]["arm_years"] == 2 * (9840 + 2 * 14160)
    assert totals["fit"]["build_cpu_s"] == 7 * 12
    assert totals["control"]["build_cpu_s"] == 6 * 12
    assert totals["known_cpu_s"] == 2040
    changed = fit.location(root, "high20", 71, True)
    record = cost.read_json(changed / "run.json")
    record["checks"].pop("added")
    with pytest.raises(ValueError, match="real control grid"):
        model = cost.read_json(fit.location(root, "high20", 71) / "run.json")
        cost.control_rows(record, model, "high20", 71, model["contract"]["control_report"])
