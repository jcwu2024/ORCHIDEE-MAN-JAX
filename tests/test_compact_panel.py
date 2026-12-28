"""The panel is incapable of issuing the old restart or a training release."""

import pytest

from research.compact_physics.supply import panel, remote, resume


def control():
    record = dict(
        site=panel.port.CONTROL,
        arm="base",
        diagnostic=True,
        training_ready=False,
        production=False,
        pair=dict(prefix_passed=True, release=False, full=False, through=1962),
        reader=dict(
            probe={"passed": True}, prefix={"pin": "x"}, days=730, values=901550, registered=False, strict_release=False
        ),
        windows=dict(passed=False, targets={"beyond": 2}, all_labels={"beyond": 8}),
        signed={"closed": True},
        control={"bits_different": 0},
        runs={"supply": {"unchanged": {"bits_different": 0}}},
        first_clock=1,
        last_clock=35040,
        total={"wall_s": 396.0},
        peak_mib=2488.16,
    )
    fixed = dict(
        sample=panel.CONTROL,
        windows=panel.port.WINDOWS,
        original_ready=False,
        release=False,
        prefix={"pin": "x"},
        cross_platform={"beyond": 2},
        platform_all={"beyond": 8},
        active_changes=0,
        **{k: {"passed": True} for k in ("daily_full", "daily_windows", "main_29")},
        **{
            k: dict(fields=15, samples=901550, beyond=0, sign_changes=0, zero_changes=0)
            for k in ("direct_linux", "direct_windows")
        },
    )
    return record, fixed


def test_research_control_is_still_refused_by_pilot():
    r, c = control()
    resources = panel.gates(r, c)
    assert resources == dict(wall_allowance_s=972.0, worker_mib=4977, free_mib=16979)
    with pytest.raises(ValueError, match="failed pilot"):
        remote.ready(r)
    for k in ("direct_linux", "direct_windows"):
        for item in ("beyond", "zero_changes", "sign_changes"):
            r, c = control()
            c[k][item] = 1
            with pytest.raises(ValueError, match="independent supervision"):
                panel.gates(r, c)


def test_cannot_mask_new_or_old_failures():
    for group, k, v in (
        ("pair", "prefix_passed", False),
        ("reader", "registered", True),
        ("control", "bits_different", 1),
        ("windows", "passed", True),
        ("signed", "closed", False),
    ):
        r, c = control()
        r[group][k] = v
        with pytest.raises(ValueError):
            panel.gates(r, c)
    r, c = control()
    c["original_ready"] = True
    with pytest.raises(ValueError):
        panel.gates(r, c)


def test_distinguish_missing_and_failed():
    r, _ = control()
    r["site"] = panel.TRIO[0]
    assert panel.prefix_checks(r) == "prefix_passed"
    r["pair"]["prefix_passed"] = False
    assert panel.prefix_checks(r) == "prefix_failed"
    r["site"] = panel.TRIO[-1]
    with pytest.raises(ValueError):
        panel.prefix_checks(r)
    r["pair"].pop("prefix_passed")
    r["pair"]["reason"] = "missing_independent_reference"
    assert panel.prefix_checks(r) == "missing_independent_reference"
    r["site"] = panel.TRIO[1]
    with pytest.raises((KeyError, ValueError)):
        panel.prefix_checks(r)


def test_no_alias_with_legacy_restart_and_fail_closed(tmp_path):
    binding = dict(scope=panel.SCOPE, original_ready=False, release=False)
    resources = panel.gates(*control())

    def inspect(home, r):
        home.mkdir()
        resume.write(home / "inspection.json", dict(panel=True))
        r["resources"] = resources

    a, pin, _, _ = resume.transact(tmp_path / "inspection", binding, inspect)
    proof = panel.evidence(binding, pin, resources)
    digest = resume.write(tmp_path / "diagnostic.json", proof)
    assert panel.confirm(tmp_path, binding, resources, digest) == proof
    assert not any(
        proof[k] for k in ("original_ready", "production", "release", "training_ready", "cross_platform_passed")
    )
    assert not (tmp_path / "restart.json").exists()
    with pytest.raises(ValueError):
        panel.confirm(tmp_path, binding, resources, "0" * 64)
    (a / "result/inspection.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed result"):
        panel.confirm(tmp_path, binding, resources, digest)


def test_only_worker_can_take_research_evidence():
    args = ["--code", "b" * 40, "--script", "a" * 64, "--quota", "e" * 64, "--cpu", "0"]
    evidence = ["--evidence", "c" * 64]
    for kind in ("check", "recheck"):
        assert panel.arguments([kind] + args).stage == kind
        with pytest.raises(ValueError):
            panel.arguments([kind] + args + evidence)
    with pytest.raises(ValueError):
        panel.arguments(["worker"] + args)
    assert panel.arguments(["worker"] + args + evidence).stage == "worker"
    assert panel.TRIO == ("103.0-095.0", "259.0-101.0", "267.0-109.0")
