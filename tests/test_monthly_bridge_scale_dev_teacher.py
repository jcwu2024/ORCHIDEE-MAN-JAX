"""Synthetic receipts for the development-only 48-year physical reference."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_scale_dev_teacher as dev
from research.monthly_coarse_graining.compact_audit import AuditError, sha
from research.monthly_coarse_graining.expand_teacher import publish


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")
    return sha(path)


def payload(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    return sha(path)


def original_case(root):
    site = dev.SITES[0]
    panel = root / dev.PANEL
    folder = panel / "cases" / site
    bundle = panel / "bundles" / site
    years = [{"year": y} for y in range(1963, 1969)]
    native = dict(
        format=1,
        mode="control",
        name="control",
        site_code=site,
        panel_selection=dev.SELECTION,
        history={"production": "synthetic"},
        physics=dev.teacher.PHYSICS,
        config=payload(root / "configs/orchidee_man_250919.yaml", b"config"),
        deck=payload(bundle / "used_run.def", b"deck"),
        start=dict(
            site=site,
            year=1963,
            initial_clock=35040,
            parameter_readback=[1, 2, 3, 4],
            checkpoint_sha256=payload(bundle / "start.pkl", b"restart"),
        ),
    )
    bundle_sha = save(bundle / "manifest.json", native)
    bundle_receipt = save(
        panel / "bundle-receipts" / f"{site}.json",
        dict(
            site=site,
            group="validation",
            selection=dev.SELECTION,
            status="admitted",
            manifest_sha256=bundle_sha,
            history=native["history"],
            parameters=native["start"]["parameter_readback"],
        ),
    )
    met = dict(counts=[365] * 6, forcing="weather data hash", years=years)
    case = dict(
        format=1,
        bundle=native,
        native_manifest=bundle_sha,
        checks={"verified": True},
        initial=payload(folder / "initial.npz", b"initial"),
        weather=save(folder / "weather/run.json", met),
    )
    case_sha = save(folder / "case.json", case)
    receipt = dict(
        site=site,
        group="validation",
        selection_sha256=dev.SELECTION,
        status="admitted",
        days=2190,
        case=str(folder),
        weather=str(panel / "weather" / site),
        bundle=str(bundle),
        case_sha256=case_sha,
        bundle_sha256=bundle_sha,
        bundle_receipt_sha256=bundle_receipt,
        initial_sha256=case["initial"],
        weather_sha256=case["weather"],
        atmosphere_sha256=met["forcing"],
        checks=case["checks"],
        years=years,
    )
    receipt_sha = save(panel / "receipts" / f"{site}.json", receipt)
    arms = {a: f"{a} hash" for a in dev.ARMS}
    old_run = dict(
        format=1,
        days=2190,
        panel=dict(selection=dev.SELECTION, group="validation", admission=receipt_sha, arms=list(dev.ARMS)),
        source={"physical": "digest"},
        script={"daily_labels": "digest"},
        origin=dict(
            case=case_sha,
            bundle=native,
            mode="control",
            initial=case["initial"],
            weather=case["weather"],
            forcing=met["forcing"],
        ),
        arms={a: {"sha": h} for a, h in arms.items()},
    )
    label = dict(
        site=site,
        group="validation",
        selection=dev.SELECTION,
        case_receipt_sha256=receipt_sha,
        status="admitted",
        days=2190,
        case_sha256=case_sha,
        run_sha256=save(panel / "labels" / site / "run.json", old_run),
        source=old_run["source"],
        script=old_run["script"],
        arms=arms,
    )
    save(panel / "label-receipts" / f"{site}.json", label)
    return site, native, case, label


def original_failure(root):
    site = dev.FAILED
    panel = root / dev.PANEL
    digest = save(
        panel / "receipts" / f"{site}.json",
        dict(site=site, group="validation", selection_sha256=dev.SELECTION, status="admitted"),
    )
    save(
        panel / "label-receipts" / f"{site}.json",
        dict(
            site=site,
            group="validation",
            selection=dev.SELECTION,
            case_receipt_sha256=digest,
            status="failed",
            reason="synthetic original warm-domain failure",
        ),
    )
    return dev.source_row(root, site, 8)


def test_exact_development_scope():
    ordered = [(s, "validation") for s in dev.ORIGINAL_ORDER]
    train = [f"train-{i}" for i in range(58)]
    dev.validate_scope(ordered, train)
    with pytest.raises(ValueError, match="disjoint 58 training stations"):
        dev.validate_scope(ordered, [*train[:-1], dev.SITES[0]])
    with pytest.raises(ValueError, match="frozen seven development"):
        dev.validate_scope(ordered[::-1], train)
    with pytest.raises(ValueError, match="registered development site and order"):
        dev.source_row(Path("."), "not-a-development-site", 1)


def test_validation_binding_and_restoration(tmp_path):
    site, native, case, label = original_case(tmp_path)
    args = SimpleNamespace(root=tmp_path)
    row = dev.source_row(tmp_path, site, 1)
    assert row["group"] == "validation" and row["arms"] == label["arms"]
    original, sources = dev.teacher.old_case, dev.b1.SOURCES
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        with dev.validation_gates():
            folder, actual, old = dev.teacher.old_case(args, row)
            assert folder == tmp_path / dev.PANEL / "bundles" / site
            assert actual == native and old == case
            assert dev.b1.SOURCES == dev.SOURCES
            raise RuntimeError("synthetic interruption")
    assert dev.teacher.old_case is original and dev.b1.SOURCES is sources

    bundle = tmp_path / dev.PANEL / "bundles" / site
    payload(bundle / "start.pkl", b"wrong initial state")
    with pytest.raises(AuditError, match="SHA-256 mismatch"):
        dev.old_case(args, row)
    payload(bundle / "start.pkl", b"restart")
    # Even an internally rehashed label from the wrong partition must fail.
    label["group"] = "train"
    save(tmp_path / dev.PANEL / "label-receipts" / f"{site}.json", label)
    with pytest.raises(ValueError, match="validation-only admission"):
        dev.source_row(tmp_path, site, 1)


def test_failure_retains_old_reason_and_opens_no_array(tmp_path, monkeypatch):
    row = original_failure(tmp_path)
    folder = tmp_path / dev.OUTPUT
    selection = "synthetic-plan"
    dev.retain_failure(folder, row, selection)
    report, digest = dev.validated_site(tmp_path, {}, selection, row, rehash=True)
    assert report["attempts"] == [] and report["status"] == "physical_failed"
    assert report["reason"] == row["original_reason"] and report["cost"]["cpu_s"] == 0
    assert not report["physical_verified"] and not list((folder / "sites" / dev.FAILED).glob("attempt-*"))
    rows = [{"site": site} for site in dev.SITES] + [dict(**report, receipt_sha256=digest)]
    plan = dict(registration="synthetic-registration", rows=[{}, {}, {}, {}, {}, {}, {}, row])
    monkeypatch.setattr(dev, "load_plan", lambda root: (plan, selection))
    publish(
        folder,
        "reference",
        dict(
            selection=selection,
            protocol=dev.PROTOCOL,
            registration=plan["registration"],
            denominator=8,
            rows=rows,
        ),
    )
    case, target, proof = dev.load_input(tmp_path, dev.FAILED, {})
    assert case is None and target is None
    assert proof == dict(
        site=dev.FAILED,
        status="physical_failed",
        reason=row["original_reason"],
        physical_verified=False,
        receipt=digest,
    )
    # An unauthorized attempt directory makes even the original failure invalid.
    (folder / "sites" / dev.FAILED / "attempt-01").mkdir()
    with pytest.raises(ValueError, match="229 remains unsimulated"):
        dev.load_input(tmp_path, dev.FAILED, {})


def test_single_admitted_input_uses_native_target(tmp_path, monkeypatch):
    from research.monthly_coarse_graining import compact_package, compact_run, window_long

    site = dev.SITES[0]
    folder = tmp_path / dev.OUTPUT
    row = dict(site=site, rank=1)
    path = folder / "sites" / site / "attempt-01"
    plan = dict(registration="synthetic-registration", rows=[row])
    selection = "synthetic-plan"
    checks = dict(case=dict(case="case hash"), control=dict(daily="daily hash", last_clock=876000))
    report = dict(
        site=site,
        status="admitted",
        reason=None,
        physical_verified=True,
        input=path.relative_to(folder).as_posix(),
        checks=checks,
        attempts=[dict(attempt=1)],
    )
    receipt = "site hash"
    record = dict(rows=[dict(**report, receipt_sha256=receipt)])
    calls = []
    monkeypatch.setattr(dev, "load_plan", lambda root: (plan, selection))
    monkeypatch.setattr(dev, "release", lambda root, p, s: (record, "summary hash"))

    def validated(root, p, s, r, *, rehash):
        calls.append((r, rehash))
        return report, receipt

    monkeypatch.setattr(dev, "validated_site", validated)
    state = SimpleNamespace(clock=35040)
    params = np.arange(1, 5, dtype=np.float64)
    days = SimpleNamespace(
        end_clock=35040 + 48 * np.arange(1, window_long.DAYS + 1),
        new_year=np.arange(window_long.DAYS) % 365 == 0,
    )
    origin = dict(
        case=checks["case"]["case"],
        bundle=dict(physics=dev.teacher.PHYSICS, start=dict(initial_clock=35040, parameter_readback=params)),
    )
    target = {
        "clock": days.end_clock,
        "obs": np.ones((window_long.DAYS, 6)),
        "carbon.valid": np.ones(window_long.DAYS, dtype=bool),
    }

    def load(where, ident, physics, learned):
        assert where == path / "cases" / site and not learned and physics == dev.teacher.PHYSICS
        return (None, state, params, days, None, None), origin, dict(years=[dict(year=y) for y in range(1963, 2011)])

    def read(where, digest):
        assert where == path / "control" / site / "daily.npz" and digest == checks["control"]["daily"]
        return target

    monkeypatch.setattr(compact_package, "load", load)
    monkeypatch.setattr(compact_package, "read_npz", read)
    monkeypatch.setattr(compact_run, "interval", lambda d, start, offset, count: d)
    case, physical, proof = dev.load_input(tmp_path, site, {})
    assert calls == [(row, True)]
    assert case.origin is origin and physical is target
    assert proof["checks"] == checks and proof["receipt"] == receipt
    target["clock"] = target["clock"] + 48
    with pytest.raises(AssertionError):
        dev.load_input(tmp_path, site, {})


def test_accepted_preserves_all_terminal_costs_and_checks_seal(tmp_path, monkeypatch):
    folder = tmp_path / dev.OUTPUT
    folder.mkdir(parents=True)
    plan = dict(registration="synthetic-registration", rows=[dict(site=s, rank=i) for i, s in enumerate(dev.ORDER, 1)])
    selection = "synthetic-plan"
    rehashes = []
    monkeypatch.setattr(dev, "load_plan", lambda root: (plan, selection))

    def validated(root, p, digest, row, *, rehash):
        rehashes.append(rehash)
        status = {2: "technical_failed", 8: "physical_failed"}.get(row["rank"], "admitted")
        cost = 0 if row["rank"] == 8 else row["rank"]
        return (
            dict(
                **row,
                status=status,
                reason=None if status == "admitted" else "synthetic failure",
                physical_verified=status == "admitted",
                cost_complete=row["rank"] != 2,
                cost=dict(cpu_s=cost, wall_s=cost, peak_mib=cost, bytes=cost, entries=cost),
            ),
            f"receipt-{row['rank']}",
        )

    monkeypatch.setattr(dev, "validated_site", validated)
    record = dev.summary(tmp_path, plan, selection, rehash=False)
    digest = publish(folder, "reference", record)
    assert record["counts"] == {"admitted": 6, "physical_failed": 1, "technical_failed": 1}
    assert record["denominator"] == 8 and not record["cost_complete"]
    assert record["costs"] == dict(cpu_s=28, wall_s=28, peak_mib=7, bytes=28, entries=28)
    rehashes.clear()
    assert dev.accepted(tmp_path) == (record, digest)
    assert rehashes == [False] * 8
    rehashes.clear()
    assert dev.accepted(tmp_path, rehash=True) == (record, digest)
    assert rehashes == [True] * 8
