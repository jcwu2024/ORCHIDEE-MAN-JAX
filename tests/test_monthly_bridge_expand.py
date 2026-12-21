from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_expand_labels as labels
from research.monthly_coarse_graining import bridge_expand_reference as ref
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.expand_teacher import publish
from research.monthly_coarse_graining.fit_horizon import write
from research.monthly_coarse_graining.fit_water import scripts

SELECTION = "a" * 64
SITE = "285.0-083.0"
ROW = dict(
    site=SITE,
    rank=5,
    partition="b" * 64,
    pool="existing",
    folder=(ref.roster.BASE / "six-year").as_posix(),
    case="c" * 64,
    initial="d" * 64,
    bundle="e" * 64,
    weather="f" * 64,
    atmosphere="0" * 64,
    arms={name: "1" * 64 for name in labels.ARMS},
    label_run="2" * 64,
)


@pytest.mark.parametrize("pool", ("existing", "candidate"))
def test_both_source_aliases_and_stage_commands_are_restored(tmp_path, monkeypatch, pool):
    row = dict(ROW, pool=pool)
    source = tmp_path / row["folder"]
    folder = source / "label-receipts"
    folder.mkdir(parents=True)
    path = folder / f"{SITE}.json"
    write(
        path,
        dict(
            site=SITE, group="train", selection=row["partition"], case_sha256=row["case"], days=2190, arms=row["arms"]
        ),
    )
    row["label_receipt"] = sha(path)
    teacher, long = ref.teacher, ref.long
    teacher_roster, long_roster, teacher_cpu = teacher.roster, long.roster, teacher.CPU
    stage_spec = teacher.stage_spec
    args = SimpleNamespace(
        root=tmp_path,
        output=tmp_path / "teacher",
        cache=tmp_path / "cache",
        cpu=22,
        registration="a" * 40,
        selection=SELECTION,
    )
    attempt = ref.attempt_path(args.output, row, 1)
    monkeypatch.setattr(teacher, "old_case", lambda *_: "original case")
    with pytest.raises(RuntimeError), labels.source_gates(tmp_path, row, 22), labels.stage_adapter(args):
        assert teacher.roster.OLD == long.roster.OLD == source.resolve()
        assert teacher.CPU == 22
        assert (
            teacher.roster.expand_selection.ORIGINAL_SHA
            == long.roster.expand_selection.ORIGINAL_SHA
            == row["partition"]
        )
        assert labels.source_preflight(args, row) == "original case"
        module, flags, _ = teacher.stage_spec(args, row, attempt, "weather")
        assert module == "compact_driver"
        assert str(source / "bundles" / SITE) in flags
        assert flags[flags.index("--days") + 1 :] == ["365"] * 48
        module, flags, _ = teacher.stage_spec(args, row, attempt, "control")
        assert module == "compact_run" and flags[flags.index("--days") + 1] == "17520"
        assert flags[flags.index("--scale") + 1 :] == ["1", "1", "1", "1"]
        module, flags, marker = teacher.stage_spec(args, row, attempt, "labels")
        assert module == "bridge_expand_labels" and marker == attempt / "labels-result.json"
        worker = labels.options(["--root", str(tmp_path), *flags])
        assert (
            worker.output,
            worker.cache,
            worker.registration,
            worker.selection,
            worker.cpu,
            worker.site,
            worker.attempt,
        ) == (args.output, args.cache, args.registration, SELECTION, 22, SITE, 1)
        raise RuntimeError("restore")
    assert teacher.roster is teacher_roster and long.roster is long_roster and teacher.CPU == teacher_cpu
    assert teacher.stage_spec is stage_spec


def artifact(path, content=b"synthetic"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return sha(path)


def physical_fixture(attempt, row):
    """Construct just the on-disk provenance schema without running a model."""
    site = row["site"]
    w, c, b = (attempt / name / site for name in ("weather", "cases", "control"))
    forcing = artifact(w / "atmosphere.npz")
    artifact(c / "weather/atmosphere.npz")
    initial = artifact(c / "initial.npz")
    daily = artifact(b / "daily.npz")
    final = artifact(b / "final.npz")
    write(w / "run.json", dict(forcing=forcing, counts=[365] * 48, years=[dict(year=y) for y in ref.teacher.YEARS]))
    weather = dict(
        pass_all=True,
        receipt=sha(w / "run.json"),
        atmosphere=forcing,
        old_weather=row["weather"],
        old_atmosphere=row["atmosphere"],
        days=17520,
        last_clock=876000,
    )
    params = [1.0, 2.0, 0.5, 1.0]
    bundle = dict(physics=ref.teacher.PHYSICS, start=dict(initial_clock=35040, parameter_readback=params))
    write(
        c / "case.json", dict(weather=weather["receipt"], initial=initial, native_manifest=row["bundle"], bundle=bundle)
    )
    case = dict(
        pass_all=True,
        case=sha(c / "case.json"),
        initial=initial,
        weather=weather["receipt"],
        bundle=row["bundle"],
        old_case=row["case"],
        old_initial=row["initial"],
    )
    write(
        b / "run.json",
        dict(
            daily=daily,
            final=final,
            days=17520,
            offset=0,
            initial_clock=35040,
            last_clock=876000,
            origin=dict(mode="control", case=case["case"], bundle=bundle, initial=initial, weather=weather["receipt"]),
            contract=dict(
                mode="control", case=case["case"], parameters=dict(zip(ref.teacher.compact_run.PARAMS, params))
            ),
            multipliers=[1.0] * 4,
            source=scripts(ref.long.SOURCE),
        ),
    )
    control = dict(
        pass_all=True,
        receipt=sha(b / "run.json"),
        daily=daily,
        final=final,
        last_clock=876000,
        old_label=dict(daily=row["arms"]["base"], report=row["label_run"]),
    )
    checks = dict(weather=weather, case=case, control=control)
    ref.validate_physical(attempt, row, checks)
    publish(attempt, "physical", checks)
    return checks


def label_fixture(attempt, row, physical, complete):
    folder = attempt / "labels" / row["site"]
    arms, statuses = {}, {}
    for name in labels.ARMS if complete else labels.ARMS[:1]:
        digest = artifact(folder / (name + ".npz"), name.encode())
        arms[name] = dict(
            sha=digest,
            prefix=dict(pass_all=True, source=dict(daily=row["arms"][name])),
            readback=dict(all_exact=True),
            last_clock=455520,
        )
        statuses[name] = dict(status="admitted")
    arms["base"]["base_control"] = dict(pass_all=True)
    status = "admitted" if complete else "technical_failed"
    if not complete:
        statuses[labels.ARMS[1]] = dict(status="technical_failed")
    record = dict(
        origin=dict(case=physical["case"]["case"]),
        old_labels=row["label_run"],
        physical=physical["control"]["receipt"],
        status=status,
        days=8760,
        source=scripts(ref.long.SOURCE),
        script=scripts(("daily_labels",)),
        method=scripts(("scale2_long",)),
        arms=arms,
        arm_status=statuses,
    )
    if complete:
        record["training_readback"] = dict(days=[2190, 8760], arms=list(labels.ARMS), exact_original_reader=True)
    write(folder / "run.json", record)
    result = dict(
        status=status,
        reason=None if complete else "synthetic interruption",
        run=sha(folder / "run.json"),
        arms={k: v["sha"] for k, v in arms.items()},
        arm_status={k: v["status"] for k, v in statuses.items()},
    )
    publish(attempt, "labels-result", result)
    return result


def start_attempt(args, row, number, provenance):
    attempt = ref.attempt_path(args.output, row, number)
    attempt.mkdir(parents=True)
    provenance = dict(**provenance, cpu=22)
    publish(attempt, "start", dict(site=row["site"], rank=row["rank"], attempt=number, **provenance))
    return attempt, provenance


def test_failed_labels_and_retry_preserve_verified_control(tmp_path, monkeypatch):
    called = []
    provenance = dict(selection=SELECTION, source=scripts(ref.SOURCES))

    def execute(args, row, selection, number, provenance):
        called.append(number)
        attempt, provenance = start_attempt(args, row, number, provenance)
        if number == 1:
            checks = physical_fixture(attempt, row)
            label_fixture(attempt, row, checks, complete=False)
            checks["label_evidence"] = ref.label_evidence(attempt, row, checks)
            status = "technical_failed"
        else:
            checks = {}
            status = "physical_failed"
        artifact(attempt / "worker.log")
        return ref.base.report_attempt(
            attempt,
            row,
            selection,
            number,
            [dict(stage="labels", cpu_s=1, returncode=1)],
            status,
            "synthetic failure",
            checks,
            provenance,
        )

    monkeypatch.setattr(ref, "execute", execute)
    args = SimpleNamespace(output=tmp_path)
    report = ref.run_site(args, ROW, SELECTION, provenance)
    assert called == [1, 2]
    assert report["status"] == "physical_failed"
    assert report["physical_verified"] and report["control"]["last_clock"] == 876000
    assert report["physical_attempt"] == f"sites/{SITE}/attempt-01"
    assert not ({"training", "input", "case", "report", "arms"} & report.keys())
    assert ref.run_site(args, ROW, SELECTION, provenance) == report
    assert called == [1, 2]
    summary = ref.summary(tmp_path, [ROW], SELECTION)
    assert summary["denominator"] == summary["physical_verified"] == 1
    assert summary["counts"]["physical_failed"] == 1 and summary["admitted_arms"] == 0
    assert summary["costs"]["cpu_s"] == 2 and not summary["cost_complete"]
    artifact(ref.attempt_path(tmp_path, ROW, 1) / "worker.log", b"changed")
    with pytest.raises(ValueError):
        ref.validate_site(tmp_path, ROW, SELECTION)


def test_complete_labels_reuse_exact_original_training_index(tmp_path, monkeypatch):
    provenance = dict(selection=SELECTION, source=scripts(ref.SOURCES))

    def execute(args, row, selection, number, provenance):
        attempt, provenance = start_attempt(args, row, number, provenance)
        checks = physical_fixture(attempt, row)
        result = label_fixture(attempt, row, checks, complete=True)
        checks["label_evidence"] = ref.label_evidence(attempt, row, checks)
        checks["labels"] = ref.long.validate_labels(attempt, row, checks["case"], checks["control"])
        assert checks["labels"]["arms"] == result["arms"]
        return ref.base.report_attempt(
            attempt,
            row,
            selection,
            number,
            [dict(stage="labels", cpu_s=1, returncode=0)],
            "admitted",
            None,
            checks,
            provenance,
        )

    monkeypatch.setattr(ref, "execute", execute)
    report = ref.run_site(SimpleNamespace(output=tmp_path), ROW, SELECTION, provenance)
    assert report["physical_verified"] and report["attempt"] == report["input"] == report["physical_attempt"]
    assert report["case"] == report["physical_case"] == report["training"]["case"]
    assert report["report"] == report["training"]["report"]
    assert tuple(report["arms"]) == labels.ARMS
    assert report["arm_status"] == dict.fromkeys(labels.ARMS, "admitted")
    assert ref.summary(tmp_path, [ROW], SELECTION)["admitted_arms"] == 5
    assert ref.validate_site(tmp_path, ROW, SELECTION, rehash=False)[0] == report
    artifact(ref.attempt_path(tmp_path, ROW, 1) / "labels" / SITE / "base.npz", b"changed")
    with pytest.raises(ValueError):
        ref.validate_site(tmp_path, ROW, SELECTION)
