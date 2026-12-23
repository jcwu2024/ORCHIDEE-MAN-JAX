import hashlib
import json

import pytest

from research.monthly_coarse_graining import teacher_bulk_release as release


def test_physical_failure_is_terminal_and_preserves_evidence(tmp_path):
    site = "101.0-097.0"
    stage = "input"
    folder = release.bulk.station(tmp_path, site) / "input-01"
    folder.mkdir(parents=True)
    launch = dict(
        site=site,
        stage=stage,
        contract=release.bulk.contract(),
        source=release.scripts(release.batch.STAGES[stage][1]),
        physics=release.store.native.PHYSICS,
        runtime=dict(source_sha256=release.store.PACKAGE, x64=True),
        precision="float64",
        backend="cpu",
    )
    (folder / "inputs.json").write_text(json.dumps(launch), encoding="utf8")
    record = dict(launch, reason="warm no-snow forcing", active={"year": 1961}, cpu_s=0.2, wall_s=0.3)
    failure = folder / "failure.json"
    failure.write_text(json.dumps(record), encoding="utf8")
    status = release.batch.status(tmp_path, site, stage)
    row, checks = release.verify_site(tmp_path, site, {stage: status})
    assert row["inputs"] is row["base"] is row["extra"] is None
    assert not checks
    assert row["failure"]["reason"] == record["reason"]
    assert row["failure"]["active"] == record["active"]
    assert row["failure"]["digest"] == status["digest"]

    with pytest.raises(ValueError, match="nonterminal failure"):
        release.verify_site(tmp_path, site, {stage: status, "native": None})
    record["reason"] = "technical error"
    failure.write_text(json.dumps(record), encoding="utf8")
    status = release.batch.status(tmp_path, site, stage)
    with pytest.raises(ValueError, match="technical"):
        release.verify_site(tmp_path, site, {stage: status})
    with pytest.raises(ValueError, match="schedule incomplete"):
        release.verify_site(tmp_path, site, {})


def test_extra_failure_keeps_externally_accepted_base(tmp_path, monkeypatch):
    site = "281.0-103.0"
    failure = dict(
        stage="extra", status="unsupported", reason="unsupported daily plant transition", active={"arm": "maint_plus"}
    )
    monkeypatch.setattr(release, "stage_chain", lambda *_: ({}, {}, {}, failure))

    def pilot(root, key, row, deep):
        assert root == tmp_path and key == site and deep
        row.update(inputs="input-pin", base="base-pin")
        return {}, [{"site": site, "arm": "base"}]

    monkeypatch.setattr(release, "pinned_pilot", pilot)
    row, checks = release.verify_site(tmp_path, site, {})
    assert (row["inputs"], row["base"], row["extra"], row["failure"]) == ("input-pin", "base-pin", None, failure)
    assert checks == [{"site": site, "arm": "base"}]


def test_short_window_files_and_reader_scope(tmp_path):
    site = "253.0-105.0"
    group = "extra"
    arms = release.production.arms(site, group)
    assert release.data.horizon(site) == 1966
    window = tmp_path / "train-1966"
    window.mkdir()

    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()

    def short(key):
        (window / f"{key}-1966.npz").write_bytes(key.encode())
        return digest(key)

    inputs = digest("input")
    entries = {
        arm: {"blocks": {str(end): digest(arm + str(end)) for end in release.store.ENDS}, "short": short(arm)}
        for arm in arms
    }
    index = dict(
        contract=release.bulk.contract(),
        design=release.design.TABLE_SHA256,
        site=site,
        group=group,
        inputs=inputs,
        begin=1961,
        last=1966,
        last_clock=6 * 17520,
        blocks={arm: {"1965": entry["blocks"]["1965"], "1966": entry["short"]} for arm, entry in entries.items()},
        year={key: short(key) for key in ("half", "raw")},
    )
    pin = release.store.seal(window, index)
    report = dict(inputs=inputs, indexes={"1966": pin}, arms=entries)
    checked = dict(
        index=pin,
        last_clock=6 * 17520,
        days=6 * 365,
        arms=4,
        files=21,
        later_arrays=0,
        norm_values=50,
        norm_max_abs=1e-9,
    )
    reader = {"checks": {"1966": checked}}
    assert release.split_check(tmp_path, site, group, 1966, report, reader, True) == checked
    checked["files"] += 1
    with pytest.raises(ValueError, match="access scope"):
        release.split_check(tmp_path, site, group, 1966, report, reader, True)
    checked["files"] -= 1
    (window / "half-1966.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed asset"):
        release.split_check(tmp_path, site, group, 1966, report, reader, True)
