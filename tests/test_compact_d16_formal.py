"""Data-only checks of the D16 mother archive, no simulations or protected labels."""

import io
import tarfile
import zipfile

import numpy as np
import pytest

from research.compact_physics.d16_formal import archive as ar
from research.compact_physics.d16_formal import dispatch, handoff, producer, publication, recovery
from research.compact_physics.d16_formal.plan import FIRST, ROLES


@pytest.mark.parametrize("role", ["train", "dev", "test"])
def test_technical_group_is_not_permission(role):
    flags = dict.fromkeys(ar.CHANNELS, False)
    assert ar.reasons(role, flags, []) == []
    flags["cold"] = True
    flags["solid_input"] = True
    assert ar.reasons(role, flags, []) == ["solid_input", "cold"]
    assert len(FIRST) * sum(ROLES.values()) == 6690


def test_rule_never_turns_on_with_unknown_history(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(ar, "plan", lambda _: {})
    with pytest.raises(ValueError, match="protected"):
        dispatch.input_map("sealed")
    with pytest.raises(ValueError, match="isolated"):
        ar.verify_shard(tmp_path / "x", "unavailable", {"role": "test"}, "production", "unknown")


def test_restore_one_member_and_reject_changed_payload(tmp_path):
    vault = tmp_path / "shards"
    vault.mkdir()
    files = []
    for i, n in enumerate((40, 10, 59)):
        key = f"x{i}"
        body = bytes(range(i + 1, i + n + 1))
        files.append(dict(key=key, sha256=ar.write(vault / (key + ".zip"), body), bytes=n))
    recovery = dispatch.parity_proof(tmp_path, 0, files)
    assert recovery["restored"] == "x0"
    assert recovery["bytes"] == 59
    data = bytearray((tmp_path / recovery["name"]).read_bytes())
    for i in (0, 2):
        dispatch.fold(np.frombuffer(data, np.uint8), (vault / f"x{i}.zip").read_bytes())
    assert data[:10] == (vault / "x1.zip").read_bytes() and not any(data[10:])


def test_claim_once(tmp_path):
    (tmp_path / "claims").mkdir()
    assert dispatch.reserve(tmp_path, "sample", 0)
    assert not dispatch.reserve(tmp_path, "sample", 1)


def test_independent_blind_reread_uses_pinned_reference_only(tmp_path, monkeypatch):
    previous, vault = tmp_path / "fake-source", tmp_path / "fake-vault"
    root = vault / "test-run"
    key = "synthetic"
    station = previous / "panel-01/test" / key
    station.mkdir(parents=True)
    root.mkdir(parents=True)
    monkeypatch.setattr(ar, "VAULT", vault)
    monkeypatch.setattr(dispatch, "PREVIOUS", previous)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setenv("TMPDIR", str(root))
    raw = ar.encode(dict(key=key, role="test", code=ar.PHYSICAL, status="complete", input=dict(days_digest="example")))
    row = dict(role="test", panel_receipt=ar.sha(raw))
    with zipfile.ZipFile(station / "column.zip", "x") as z:
        z.writestr("run.json", raw)
        z.writestr("receipt", ar.sha(raw) + "\n")
    monkeypatch.setenv("COMPACT_ROUTE", "public")
    with pytest.raises(ValueError, match="blind reference"):
        dispatch.rebind_reference(key, row, root)
    monkeypatch.setenv("COMPACT_ROUTE", "sealed")
    assert dispatch.rebind_reference(key, row, root) == dict(row, days_digest="example")
    with pytest.raises(ValueError, match="source receipt"):
        dispatch.rebind_reference(key, dict(row, panel_receipt="wrong"), root)
    with pytest.raises(ValueError, match="blind reference"):
        dispatch.rebind_reference(key, row, tmp_path)


def test_checksum_and_negative_zero():
    fields = {"fraction": np.array([1.0, -0.0])}
    buf, pin = ar.packet(fields)
    assert ar.signature(ar.decode(buf, pin)) == pin["arrays"]
    with pytest.raises(ValueError):
        ar.decode(buf + b" ", pin)
    with pytest.raises(ValueError):
        producer.compare(fields, {"fraction": np.array([1.0, 0.0])})
    with pytest.raises(ValueError):
        ar.packet({"bad": np.array([float("nan")])})
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        assert z.namelist() == ["fraction.npy"]


def test_task_clock_and_hex_pins():
    assert [((i - 1961) * 17520, (i - 1956) * 17520) for i in FIRST] == [
        (n * 87600, (n + 1) * 87600) for n in range(10)
    ]
    assert len(ar.SPLIT) == len(ar.PLAN) == 64 and dispatch.BUDGET == 1036800


def test_public_handoff_guards_all_carries_and_historical_flags():
    key = "331.0-067.0"
    row = dict(role="train", njsc=2, previous=False, strict_water=False, panel="4" * 64)
    identity = dict(kind="production", code="2" * 40, job="55", physical=ar.PHYSICAL, source_id=ar.SOURCE)
    record = dict(
        **identity,
        key=key,
        role="train",
        njsc=2,
        prior_363=False,
        strict_water=False,
        panel=row["panel"],
        technical=True,
        fit_authorized=False,
        independent_certified=False,
        status="complete",
        windows=[],
        path="batch-01/shards/" + key + ".zip",
        bytes=10,
        sha256="1" * 64,
        receipt="2" * 64,
        cpu_s=5,
        rss_kib=30,
    )
    identity["label"] = "batch-01"
    for i, first in enumerate(FIRST):
        flags = dict.fromkeys(ar.CHANNELS, False)
        flags.update(dry_review=first == 1976, water_warning=first == 2006)
        reasons = ar.reasons("train", flags, [])
        record["windows"].append(
            dict(
                first=first,
                last=first + 4,
                before=87600 * i,
                after=87600 * (i + 1),
                role="train",
                njsc=2,
                prefix=f"{first}/",
                technical=True,
                fit_authorized=False,
                params=[1.0, 2.0, 3.0, 4.0],
                start=f"{i:064x}",
                end=f"{i + 1:064x}",
                receipt="9" * 64,
                flags=flags,
                eligible=not reasons,
                reasons=reasons,
                strict_water=not flags["water_warning"],
            )
        )
    handoff.verify_record(key, record, row, identity, {2006})
    assert handoff.group_counts([record])["eligible"] == 8
    with pytest.raises(ValueError, match="public|nonsealed"):
        handoff.verify_record(key, record, dict(row, role="test"), identity, {2006})
    with pytest.raises(ValueError, match="original restrictions"):
        handoff.verify_record(key, record, row, identity, {2001})
    record["windows"][3]["eligible"] = True
    with pytest.raises(ValueError, match="technical vote"):
        handoff.verify_record(key, record, row, identity, {2006})
    record["windows"][3]["eligible"] = False
    record["windows"][7]["start"] = "8" * 64
    with pytest.raises(ValueError, match="carry"):
        handoff.verify_record(key, record, row, identity, {2006})


def test_first_native_projection_and_checks():
    diag = {
        k: np.arange(48, dtype=float)
        for k in (
            *producer.events.SIDE,
            *producer.origin.HALF_HOUR,
            *producer.origin.PROFILES,
            "lai",
            "vcmax",
            "temp_growth",
        )
    }
    checks = dict(balances={k: diag[k].copy() for k in producer.contract.CHANNELS})
    edge = {"original": np.array([1, 2])}
    first = object()
    values = (np.array(1), edge, {}, {}, checks, first)
    result = producer.extract_first(values, diag)
    assert result[-1] is first and list(edge) == ["original"]
    assert result[1]["lai"].shape == (1,)
    assert result[1]["lai"][0] == diag["lai"][0]
    for name in (*producer.origin.HALF_HOUR, *producer.origin.PROFILES):
        np.testing.assert_array_equal(result[1][name], diag[name][None])
    for name in producer.events.SIDE:
        np.testing.assert_array_equal(result[4][name], diag[name][None])
    checks["balances"]["soil_balance"][0] = -0.0
    with pytest.raises(ValueError, match="trajectory"):
        producer.extract_first(values, diag)


@pytest.mark.parametrize("blind", [False, True])
def test_supplement_exact_exclusion_and_opaque_receipt(tmp_path, monkeypatch, blind):
    monkeypatch.setattr(ar, "TRANSFER", tmp_path / "transfer")
    monkeypatch.setattr(ar, "OUTPUT", tmp_path / "open")
    monkeypatch.setattr(ar, "VAULT", tmp_path / "locked")
    monkeypatch.setenv("SLURM_JOB_ID", "other")
    route = "sealed" if blind else "public"
    root = (ar.VAULT if blind else ar.OUTPUT) / recovery.FOLLOW
    home = root.parent / recovery.INITIAL
    root.mkdir(parents=True)
    (home / "shards").mkdir(parents=True)
    (ar.TRANSFER / "permits").mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(root))
    monkeypatch.setenv("COMPACT_ROUTE", route)
    rows = {f"synthetic{i}": dict(role="test" if blind else "train", panel=str(i)) for i in range(150 if blind else 2)}
    keys = list(rows)

    def index(label, job, code, group, missing):
        sites = {
            k: dict(
                key=k,
                code=code,
                job=job,
                **rows[k],
                technical=True,
                fit_authorized=False,
                independent_certified=False,
                status="complete",
                path=f"{label}/shards/{k}.zip",
                windows=[dict(technical=True, fit_authorized=False)] * 10,
            )
            for k in group
        }
        return dict(
            **ar.BIND,
            kind="production",
            label=label,
            job=job,
            code=code,
            sites=sites,
            expected=len(group) + len(missing),
            failed_ranks=[],
            errors=[],
            root=root.parent.as_posix(),
            fit_authorized=False,
            missing=missing,
        )

    def signed(dest, m):
        token = ar.write(dest / "index.json", ar.encode(m))
        ar.write(dest / "index.sha256", (token + "\n").encode())
        return token

    previous = index(recovery.INITIAL, recovery.FIRST_JOB, recovery.FIRST_CODE, keys[:-1], keys[-1:])
    prior = signed(home, previous)
    for k in keys[:-1]:
        (home / "shards" / (k + ".zip")).write_bytes(b"example")
    ack = dict(
        code=recovery.FIRST_CODE,
        job=recovery.FIRST_JOB,
        stored=len(keys) - 1,
        expected=len(keys),
        missing=1,
        fit_authorized=False,
    )
    pin = ar.write(ar.TRANSFER / "permits/batch-01-counts.json", ar.encode(ack))
    permit = dict(
        prior=[recovery.INITIAL],
        label=recovery.FOLLOW,
        first_job=recovery.FIRST_JOB,
        used=24,
        public_keys_sha=ar.sha(ar.encode(keys[-1:])),
        public_index_sha=prior,
        sealed_counts_sha=pin,
    )
    assert recovery.schedule(root, rows, permit) == keys[-1:]
    with pytest.raises(ValueError, match="digest|subset"):
        recovery.schedule(root, rows, dict(permit, public_keys_sha="wrong", sealed_counts_sha="wrong"))
    monkeypatch.setenv("COMPACT_ROUTE", "public" if blind else "sealed")
    with pytest.raises(ValueError, match="isolated"):
        recovery.schedule(root, rows, permit)
    monkeypatch.setenv("COMPACT_ROUTE", route)
    with pytest.raises(ValueError, match="orphan"):
        recovery.subset(previous, {k + ".zip" for k in keys}, rows)
    current = index(recovery.FOLLOW, "other", "new", keys[-1:], [])
    right = signed(root, current)
    with pytest.raises(ValueError, match="duplicates"):
        recovery.combine(previous, index(recovery.FOLLOW, "other", "new", keys[:1], []), rows, prior, right)
    combined = recovery.finish(root, rows)
    m = recovery.manifest(root / "combined.json", combined)
    assert not m["missing"] and not m["fit_authorized"] and len(m["sites"]) == len(keys)
    assert m["sites"][keys[0]]["code"] == recovery.FIRST_CODE and m["sites"][keys[-1]]["code"] == "new"
    output = tmp_path / "bundle"
    if blind:
        with pytest.raises(ValueError, match="public"):
            publication.publish_batch(home, output, prior, rows)
        with pytest.raises(ValueError, match="publication identity"):
            publication.verify_parts(m, [previous, current], rows)
        assert not output.exists()
    else:
        publication.publish_batch(home, output, prior, rows)
        publication.publish_batch(root, output, right, rows)
        ar.write(output / "index.json", ar.encode(m))
        ar.write(output / "index.sha256", (combined + "\n").encode())
        ar.write(output / "SHA256SUMS", publication.checksums(output, ["index.json", "index.sha256"]))
        released, parts, routes = publication.verify_joint(output, rows, combined)
        assert (
            released == m
            and parts == [previous, current]
            and routes == dict(synthetic0="batch-01", synthetic1="batch-02")
        )
        with pytest.raises(ValueError, match="published digest"):
            publication.verify_joint(output, rows, "1" * 64)
        with pytest.raises(ValueError, match="station partition"):
            publication.verify_joint(output, {k: dict(role="test") for k in rows}, combined)
        released["sites"][keys[0]]["code"] = "new"
        with pytest.raises(ValueError, match="station partition"):
            publication.verify_parts(released, parts, rows)
        parts[-1]["job"] = "edited"
        with pytest.raises(ValueError, match="batch seal"):
            publication.verify_parts(m, parts, rows)
    current["sites"][keys[-1]]["windows"][0]["fit_authorized"] = True
    with pytest.raises(ValueError, match="lineage"):
        recovery.combine(previous, current, rows, prior, right)
    out = ar.TRANSFER / "permits/batch-02-cumulative.json"
    assert out.exists() == blind
    if blind:
        assert out.read_bytes() == ar.encode(dict(ack, job="other", code="new", stored=150, missing=0, verified=True))


def test_attempt_keeps_error_without_counting_a_missing_archive(tmp_path):
    base = dict(**ar.BIND, kind="production", job="750", code="1" * 40, label="batch-01", rank=0)
    rows = {"unfinished": {"role": "dev"}}
    journal = ar.encode(
        dict(
            **base,
            results=[],
            errors={"unfinished": "establishment mismatch"},
            runtime=dict(
                runtime=dict(backend="cpu", x64=True), module=(ar.BASE / "jax_orchidee/__init__.py").as_posix()
            ),
        )
    )
    report = ar.sha(journal)
    raw = ar.encode(dict(**base, ok=False, errors=1, report=report, keys=[], recovery=None))
    contents = {"rank-0/report.json": journal, "rank-0/pin": (report + "\n").encode(), "read-0.json": raw}
    with tarfile.open(tmp_path / "receipts.tar", "w") as t:
        for name, payload in contents.items():
            f = tarfile.TarInfo(name)
            f.size = len(payload)
            t.addfile(f, io.BytesIO(payload))
    identity = dict(
        **base,
        root=ar.OUTPUT.as_posix(),
        sites={},
        missing=["unfinished"],
        errors=["unfinished"],
        receipts=[dict(rank=0, report=report, sha256=ar.sha(raw))],
        failed_ranks=[0],
        fit_authorized=False,
    )
    proof = handoff.audit_members(tmp_path, rows, identity, "750", {})
    assert proof["readers"] == 1 and proof["parity_bytes"] == 0
    with pytest.raises(ValueError, match="unresolved error"):
        handoff.audit_members(tmp_path, rows, dict(identity, missing=[]), "750", {})
    with pytest.raises(ValueError, match="reader"):
        handoff.audit_members(tmp_path, rows, dict(identity, errors=[]), "750", {})
    with pytest.raises(ValueError, match="public production root"):
        handoff.audit_members(tmp_path, rows, dict(identity, root=ar.VAULT.as_posix()), "750", {})
