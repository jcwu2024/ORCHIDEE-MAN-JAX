"""Synthetic B27a coverage acquisition and receipt verification."""

from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil
import pytest
from test_monthly_bridge_enrich_reference import SITE, Compiler, install_execution, make_args, make_days
from test_monthly_bridge_enrich_reference import tiny as base_fixture  # noqa: F401

from research.monthly_coarse_graining import bridge_coverage_reference as cover


@pytest.fixture
def coverage(base_fixture, monkeypatch):  # noqa: F811
    tiny = base_fixture
    monkeypatch.setattr(cover, "DAYS", 365)
    monkeypatch.setattr(cover, "SITES", (SITE,))
    monkeypatch.setattr(cover, "BASE", Path("coverage"))
    monkeypatch.setattr(cover, "source_for", lambda *_: tiny.source)
    monkeypatch.setattr(cover.prior, "Compiler", Compiler)
    monkeypatch.setattr(cover, "frozen_contract", lambda *_: (tiny.spec, tiny.stamp))
    tiny.spec.update(
        protocol=cover.PLAN_SHA,
        source=cover.scripts(cover.SOURCES),
        parent=dict(teacher=cover.B23_TEACHER, verification=cover.B23_VERIFICATION),
        prior_rows={SITE: dict(receipt="old-receipt", report="old-report", zero_control=True, arms={"1.2": {}})},
    )
    tiny.output = cover.folder_of(tiny.root)
    return tiny


def attempt(fixture, number=1):
    compiler = Compiler()
    result = cover.process_attempt(
        make_args(fixture),
        fixture.spec,
        fixture.stamp,
        SITE,
        fixture.data,
        compiler,
        psutil.Process(),
        fixture.ids,
        number,
    )
    return result, compiler


def summary(fixture):
    return cover.site_summary(
        fixture.root,
        fixture.output,
        fixture.spec,
        fixture.stamp,
        SITE,
        rehash=True,
    )


def test_frozen_24_site_roster_and_exposure():
    omitted = tuple(f"omitted-{i}" for i in range(14))
    additions = (*omitted[:10], "outside-1", "outside-2")
    transfer = omitted[10:]
    assert cover.select((*cover.SITES, *omitted), additions, transfer) == cover.SITES
    with pytest.raises(ValueError, match="frozen ordered"):
        cover.select((*reversed(cover.SITES), *omitted), additions, transfer)
    pieces = [cover.roster("batch", i) for i in range(3)]
    assert pieces == [cover.SITES[1:][i::3] for i in range(3)]
    assert sorted(site for piece in pieces for site in piece) == sorted(cover.SITES[1:])
    assert cover.roster("pilot") == cover.SITES[:1]
    days = make_days([318.57, 322.48])
    changed = cover.changed_days(days, 1.1)
    expected = cover.prior.expected_exposure({"co2": [318.57, 322.48]}, 1.1)
    assert cover.prior.exposure(days, changed, 1.1, {"co2": [318.57, 322.48]}) == expected


def test_full_public_label_and_verification_seal(coverage, monkeypatch):
    install_execution(monkeypatch, coverage)
    receipt, compiler = attempt(coverage)
    assert compiler.calls == 6 and receipt["status"] == "admitted" and receipt["zero_control"]
    assert tuple(receipt["arms"]["1.1"]) == cover.ARMS
    assert not receipt["unattempted"] and not receipt["unverified"]
    assert "c100-base-diagnostic.npz" not in receipt["files"]
    row = summary(coverage)
    for arm in cover.ARMS:
        params, fields = cover.read(coverage.root, row, coverage.case, 1.1, arm)
        np.testing.assert_array_equal(params, coverage.case.params * np.asarray(cover.prior.native.ARMS[arm]))
        np.testing.assert_array_equal(fields["growth"], 0.5 + 1.1 - 1)
        del fields
    with pytest.raises(ValueError, match="did not complete"):
        cover.read(coverage.root, row, coverage.case, 1.2, "base")
    bad_row = dict(row, arms={"1.1": {**row["arms"]["1.1"], "base": "wrong-sha"}})
    with pytest.raises(ValueError, match="concentration or label proof"):
        cover.read(coverage.root, bad_row, coverage.case, 1.1, "base")
    for phase, shard in [("pilot", None), *(("batch", i) for i in range(3))]:
        cover.collect(
            make_args(coverage, phase, shard),
            coverage.spec,
            coverage.stamp,
            coverage.data,
            psutil.Process(),
            coverage.ids,
            (process_time(), perf_counter()),
        )
    record, key = cover.finalize(
        make_args(coverage, "finalize"),
        coverage.spec,
        coverage.stamp,
        coverage.data,
        psutil.Process(),
        coverage.ids,
        (process_time(), perf_counter()),
    )
    assert record["summary"]["zero_controls"] == 1 and record["summary"]["new_labels"] == 5
    with pytest.raises(ValueError, match="verification"):
        cover.sealed(coverage.root, coverage.spec["runtime"], coverage.data)
    cover.verification(
        make_args(coverage, "verify"),
        coverage.spec,
        coverage.stamp,
        coverage.data,
        psutil.Process(),
        coverage.ids,
        (process_time(), perf_counter()),
    )
    rows, proof = cover.sealed(coverage.root, coverage.spec["runtime"], coverage.data)
    assert rows[SITE] == row and proof["teacher"] == key and proof["all_admitted"]
    assert proof["parent"]["teacher"] == cover.B23_TEACHER
    assert proof["verification"] == cover.sha(coverage.output / "verification/attempt-0001/run.json")


@pytest.mark.parametrize("shift, admitted", [(2e-9, True), (2e-7, False)])
def test_nonexact_control_has_diagnostic_bytes(coverage, monkeypatch, shift, admitted):
    install_execution(monkeypatch, coverage, zero_shift=shift)
    receipt, _ = attempt(coverage)
    assert receipt["zero_control"] == admitted
    assert receipt["status"] == ("admitted" if admitted else "physical_failed")
    assert "c100-base-diagnostic.npz" in receipt["files"]
    verified = cover.verify_site(coverage.root, coverage.spec, coverage.stamp, coverage.data, SITE, summary(coverage))
    assert verified["attempts"][0]["zero"]["certified"] == admitted


def test_science_failure_is_terminal(coverage, monkeypatch):
    install_execution(monkeypatch, coverage, science="c110-base")
    receipt, compiler = attempt(coverage)
    assert receipt["status"] == "physical_failed" and receipt["zero_control"] and compiler.calls == 6
    assert receipt["failures"]["c110-base"]["phase"] == "native audit"
    assert set(receipt["arms"]["1.1"]) == set(cover.ARMS) - {"base"}
    cover.process_site(
        make_args(coverage),
        coverage.spec,
        coverage.stamp,
        SITE,
        coverage.data,
        compiler,
        psutil.Process(),
        coverage.ids,
    )
    assert len(summary(coverage)["attempts"]) == 1 and compiler.calls == 6


def test_technical_retry_retains_original_attempt_and_rejects_corrupt_data(coverage, monkeypatch):
    install_execution(monkeypatch, coverage, technical="c110-base")
    receipt, compiler = attempt(coverage)
    assert receipt["status"] == "technical_failed" and receipt["zero_control"] and compiler.calls == 2
    assert receipt["unattempted"] == list(cover.LABELS[2:])
    original = summary(coverage)["receipt"]
    install_execution(monkeypatch, coverage)
    cover.process_site(
        make_args(coverage),
        coverage.spec,
        coverage.stamp,
        SITE,
        coverage.data,
        Compiler(),
        psutil.Process(),
        coverage.ids,
    )
    row = summary(coverage)
    assert row["status"] == "admitted" and row["attempts"][0]["receipt"] == original
    path = coverage.root / row["folder"] / "c110-base.npz"
    with path.open("r+b") as handle:
        handle.seek(-1, 2)
        value = handle.read(1)
        handle.seek(-1, 2)
        handle.write(bytes([value[0] ^ 1]))
    with pytest.raises(ValueError, match="changed"):
        cover.read(coverage.root, row, coverage.case, 1.1, "base")
    with pytest.raises(ValueError, match="digest"):
        summary(coverage)


def test_interrupted_attempt_is_sealed_before_retry(coverage, monkeypatch):
    install_execution(monkeypatch, coverage)
    folder = coverage.output / "sites" / SITE / "attempt-0001"
    folder.mkdir(parents=True)
    cover.process_site(
        make_args(coverage),
        coverage.spec,
        coverage.stamp,
        SITE,
        coverage.data,
        Compiler(),
        psutil.Process(),
        coverage.ids,
    )
    row = summary(coverage)
    assert row["status"] == "admitted" and len(row["attempts"]) == 2
    interrupted = cover.read_json(folder / "attempt.json")
    assert interrupted["status"] == "technical_failed" and interrupted["interrupted"]
    assert interrupted["unattempted"] == list(cover.LABELS) and interrupted["cpu_s"] is None
    proof = cover.verify_site(coverage.root, coverage.spec, coverage.stamp, coverage.data, SITE, row)
    assert proof["attempts"][0]["zero"]["status"] == "unattempted"
