"""Small contract checks. No original driver, target, station state or model run."""

import pytest

from research.compact_physics.supply import protocol


def test_fixed_panel_and_joint_anchors():
    assert len(protocol.EIGHT) == 8
    assert len(protocol.SIX) == 6
    assert len(set(protocol.STATIONS)) == 14
    assert "273.0-103.0" in protocol.SIX
    assert "273.0-101.0" not in protocol.STATIONS
    assert set(protocol.STATIONS) <= protocol.source.roster().keys()
    for s in protocol.EIGHT:
        use, rows = protocol.archived(s)
        assert rows["native"]["receipt"] == use["native"]
        assert len({v["receipt"] for v in rows.values()}) == 4


def test_outside_panel_fails_before_read():
    with pytest.raises(ValueError, match="not in the declared panel"):
        protocol.origin(None, None, "273.0-101.0")


@pytest.mark.parametrize(
    ("old", "main", "method", "expected"),
    [
        ("full_daily", "full_biomass_reference", False, "daily_only"),
        ("full_daily", "full_biomass_reference", True, "research_only"),
        ("full_daily", "isolate_full_outside", True, "isolate"),
        ("pending", "isolate_open_legacy", False, "isolate"),
        ("pending", "needs_full_check", False, "pending"),
        ("pending", "old_reference_only", False, "pending"),
        ("compact_labels", "full_biomass_reference", False, "strict_view"),
    ],
)
def test_joint_advice_keeps_both_gates(old, main, method, expected):
    from research.compact_physics.supply.sample import purpose

    assert purpose(old, main, method) == expected


def test_uptake_caps_and_area_are_distinct_from_dynamic_cover():
    import numpy as np

    from research.compact_physics.supply import water

    h = np.array([0.0, 1e-8, 1.0, 1.0])
    us = np.zeros((4, 11))
    us[:, 1] = h * 0.75
    us[:, 2] = h * 0.25
    area = np.array([1.0, 1.0, 0.5, 0.0])
    v = np.array([0.0, 0.0, 0.125, 0.0])
    q = water.allocation(v, us, h, area)
    np.testing.assert_array_equal(q.sum(1), [0.0, 0.0, 0.25, 0.0])
    with pytest.raises(ValueError, match="non-unit"):
        water.partition(v, q, us, h, area)
    a = np.ones_like(h)
    result = water.partition(v, q / 2, us, h, a, roots=us[:, ::-1], compact=True)
    assert result["disabled"] == 2 and result["root_proxy"]["peak_mm"] > 0
    with pytest.raises(ValueError, match="ledger"):
        water.partition(v, q, us, h, a)


def test_signed_potential_is_not_actual():
    import numpy as np

    from research.compact_physics.supply import water

    a = np.array([-0.0, 0.0, 0.125])
    b = np.array([-0.2, 0.1, 0.25])
    read = water.factors(a, b, np.array([0.0, 0.0, 0.25]), np.array([0.2, 0.2, 0.5]), np.arange(1, 4))
    assert read["negative"] == 1 and read["distinct_at_zero"] == 2
    assert not water.same(a, abs(a))
    assert water.round_trip({"transpot": b, "transpir": a})["raw"] == 48
    with pytest.raises(ValueError, match="different ENERBIL"):
        water.factors(a, b, np.ones(3), np.ones(3), np.arange(1, 4))


def test_supply_reentry_interrupt_and_corrupt(tmp_path):
    from research.compact_physics.supply import resume

    station = tmp_path / "site"
    link = dict(plan="alpha", role="diagnostic")

    def stop(home, r):
        home.mkdir()
        (home / "result").write_bytes(b"unfinished")
        raise RuntimeError("simulated process failure")

    with pytest.raises(RuntimeError):
        resume.transact(station, link, stop)
    (failed,) = station.glob("attempt-*")
    assert (failed / "failure.json").is_file()
    with pytest.raises(ValueError, match="missing preflight"):
        resume.transact(station, link, stop, require_existing=True)

    def succeed(home, r):
        home.mkdir()
        (home / "result").write_bytes(b"completed")

    folder, pin, r, skipped = resume.transact(station, link, succeed)
    assert not skipped and folder != failed and not r["production"]
    a, b, c, skipped = resume.transact(station, link, stop, require_existing=True)
    assert skipped and (a, b, c) == (folder, pin, r)
    assert len(list(station.glob("attempt-*"))) == 2
    assert (failed / "result/result").read_bytes() == b"unfinished"
    with pytest.raises(ValueError, match="different attempt identity"):
        resume.transact(station, {**link, "plan": "beta"}, stop)
    (folder / "result/result").write_bytes(b"changed!!")
    with pytest.raises(ValueError, match="changed result"):
        resume.transact(station, link, stop)


def test_supply_write_once_and_double_completion(tmp_path):
    import shutil

    from research.compact_physics.supply import resume

    marker = tmp_path / "marker"
    resume.write(marker, {"a": 1})
    with pytest.raises(FileExistsError):
        resume.write(marker, {"a": 2})
    assert marker.read_bytes() == resume.dump({"a": 1})

    def emit(home, r):
        home.mkdir()
        resume.write(home / "label", {"clock": 48})

    x, _, _, _ = resume.transact(tmp_path, {"a": 1}, emit)
    shutil.copytree(x, tmp_path / "attempt-second")
    with pytest.raises(ValueError, match="duplicate completions"):
        resume.unchanged(tmp_path, {"a": 1})


def test_preflight_allocation_and_incomplete_reference():
    from types import SimpleNamespace

    from research.compact_physics.supply import match, remote
    from research.compact_physics.supply import portable as port

    ctl = remote.select("sample")
    others = [remote.select("worker", str(k)) for k in range(3)]
    assert ctl == remote.select("restart") == port.CONTROL
    assert tuple([ctl] + others) == remote.PILOT and len(set(remote.PILOT)) == 4
    assert port.identity("paired")["roster"] == list(protocol.EIGHT)
    assert port.identity("negative")["roster"] == ["267.0-109.0", "275.0-105.0"]
    with pytest.raises(ValueError, match="worker number"):
        remote.select("worker", "3")
    missing = match.pair(None, None, SimpleNamespace(ref=None, years=50))
    assert not missing["release"] and not missing["full"] and missing["events"][0]["reason"] == "unverified"


def test_preflight_no_local_worker():
    from research.compact_physics.supply import remote

    flags = ["--code", "0" * 40, "--pin", "1" * 64, "--script", "2" * 64, "--quota", "3" * 64, "--cpu", "0"]
    with pytest.raises(ValueError, match="invalid ready"):
        remote.arguments(["worker", *flags])
    with pytest.raises(ValueError, match="remote isolated checkout"):
        remote.check_paths(remote.arguments(["worker", *flags, "--ready", "4" * 64]))
    with pytest.raises(ValueError, match="unexpected restart"):
        remote.arguments(["sample", *flags, "--ready", "4" * 64])


def test_preflight_limits_are_not_filesystem_free_space():
    from research.compact_physics.supply import remote

    live = dict(
        used_kib=1,
        limit_kib=4 * 2**20,
        used_entries=1,
        limit_entries=10000,
        reserved_kib=0,
        reserved_entries=0,
        account="liwei",
        grace_active=False,
        raw_sha256="0" * 64,
        observed_utc="2026-12-28T00:00:00Z",
    )
    assert remote.capacity(live)["free_entries"] == 9999
    for worse in (
        dict(used_kib=5 * 2**20),
        dict(reserved_kib=3 * 2**20),
        dict(grace_active=True),
        dict(limit_entries=2000),
    ):
        with pytest.raises(ValueError):
            remote.capacity({**live, **worse})
    r = dict(
        site=remote.PILOT[0],
        pair=dict(prefix_passed=True),
        windows=dict(passed=True),
        reader=dict(probe=dict(passed=True), values=901550),
        control=dict(bits_different=0),
        runs=dict(supply=dict(unchanged=dict(bits_different=0))),
        last_clock=35040,
        training_ready=False,
        total=dict(wall_s=100.0),
        peak_mib=1650.0,
    )
    assert remote.ready(r) == dict(worker_mib=4096, wall_allowance_s=380.0, free_mib=14336)
    with pytest.raises(ValueError, match="wall time"):
        remote.ready({**r, "total": dict(wall_s=520.0)})
    for bad in (
        dict(last_clock=17520),
        dict(windows=dict(passed=False)),
        dict(control=dict(bits_different=1)),
        dict(pair=dict(prefix_passed=False)),
    ):
        with pytest.raises(ValueError, match="failed pilot"):
            remote.ready({**r, **bad})


def test_side_observer_uses_solver_arguments_and_restores(monkeypatch):
    from types import SimpleNamespace as Box

    import numpy as np

    from research.compact_physics.supply import observe

    v = np.arange(11, dtype=float)
    old = Box(soil=Box(soil=Box(us=v, roots=v * 2), store=1.0))
    model, hy = observe.phase_scan.model, observe.transition.hy

    def exchange(*args):
        return None, Box(vbeta3=0.1, vbeta3pot=0.3), Box(transpot=7.0, vevapp=8.0)

    token = object()

    def tile(**kw):
        return token

    monkeypatch.setattr(model, "exchange_step", exchange)
    monkeypatch.setattr(hy, "hydrol_soil_tile_explicit_step", tile)

    def core(*args, observe):
        assert observe
        model.exchange_step()
        assert (
            hy.hydrol_soil_tile_explicit_step(
                soil_tile_index=4,
                ok_freeze_cwrr=True,
                rootsink=(v * 3)[None],
                mask_soiltile=[1.0],
                precisol_ns_tile=[0.2],
                ae_ns_tile=[0.125],
            )
            is token
        )
        return (old, None), (None, Box(runoff=0.25, drainage=0.5), None, None, dict(us=v / 2, roots=v, mc=v + 1))

    nxt, output = observe.tap(core)(None, None, None, (old, None), None, observe=True)
    assert nxt[0] is old and model.exchange_step is exchange and hy.hydrol_soil_tile_explicit_step is tile
    side = output[-1]["supply"]
    np.testing.assert_array_equal(side["rootsink"], v * 3)
    assert side["transpot"] == 7.0 and side["us_in"] is v

    def fail(*args, **kw):
        raise ValueError("test")

    with pytest.raises(ValueError, match="test"):
        observe.tap(fail)(None, None, None, (old, None), None, observe=True)
    assert model.exchange_step is exchange and hy.hydrol_soil_tile_explicit_step is tile


def test_side_ledger_checks_clock_unit_area_and_roots_at_year_reset():
    """Algebraic arrays only. No driver or model execution."""
    from types import SimpleNamespace as Box

    import numpy as np

    from research.compact_physics.supply import observe

    area = np.ones((365, 48))
    profile = np.zeros((365, 48, 11))
    profile[:, :, 0] = 1.0
    b = profile[0, 0]
    a = area / 8
    soil = Box(mc=b, us=b, roots=b[::-1])
    col = Box(clock=17520, fast=Box(soil=Box(soil=soil, store=0.0)))
    site = Box(initial_roots=b, water=Box(dz=b), heat=Box(veget_max=[[0.0, 1.0]]))
    z = dict(
        clock=np.arange(366, 731) * 48,
        transpir=a,
        wet=a * 0,
        bare=a * 0,
        humrel=area,
        moisture=profile[:, 0],
        store=np.zeros(365),
        us=profile[:, 0],
        roots=profile[:, 0],
    )
    x = dict(
        us_in=profile,
        us_out=profile,
        roots_in=profile,
        roots_out=profile,
        transpot=a * 2,
        beta=a,
        beta_pot=a * 2,
        area=area,
        ground=a,
        ae=a * 0,
        rootsink=profile / 8,
        runoff=a * 0,
        drainage=a * 0,
        total=profile,
        vevapp=a,
        store_out=a * 0,
    )
    assert max(observe.audit(x, z, site, col, a)["errors"].values()) == 0
    assert observe.side({k: x[k] for k in observe.SIDE}, z)["bytes"] == 17520 * 13 * 8
    for bad in (dict(area=a), dict(rootsink=profile / 7), dict(ground=a * 0)):
        with pytest.raises(ValueError):
            observe.audit({**x, **bad}, z, site, col, a)
    with pytest.raises(AssertionError):
        observe.audit(x, {**z, "clock": z["clock"] - 48}, site, col, a)
    col.clock = 0
    with pytest.raises(AssertionError):
        observe.audit(x, {**z, "clock": z["clock"] - 17520}, site, col, a)


def test_pilot_script_resource_contract_and_identity():
    from pathlib import Path

    from research.compact_physics.supply import portable, remote

    b = Path(remote.__file__).with_name("pilot.sh").read_bytes()
    assert b.startswith(b"#!/usr/bin/env bash\n") and b.endswith(b"\n") and b"\r" not in b
    s = b.decode()
    directives = [row.removeprefix("#SBATCH ") for row in s.splitlines() if row.startswith("#SBATCH ")]
    assert sorted(directives) == sorted(
        [
            "--job-name=compact-check",
            "--partition=cnall",
            "--nodes=1",
            "--ntasks=3",
            "--cpus-per-task=1",
            "--time=00:20:00",
            "--no-requeue",
            "--output=compact-%j.out",
            "--error=compact-%j.err",
        ]
    )
    assert "exec srun --nodes=1 --ntasks=3 --cpus-per-task=1 --exact --cpu-bind=cores --kill-on-bad-exit=0" in s
    assert remote.LAUNCHER in s and portable.MOTHER in s and portable.source.PHYSICS in s
    assert not any(line.lstrip().startswith(("sbatch", "ssh", "scp", "git pull")) for line in s.splitlines())
    assert "research.compact_physics.supply.remote" in s


def test_report_round_trip_keeps_zero_control_key(tmp_path):
    """Identical fields tie in the comparison. The JSON serializer sorts keys."""
    import json

    import numpy as np

    from research.compact_physics.supply import portable, resume, stream
    from research.monthly_coarse_graining import teacher50_store as store

    runs = {}
    for mode in ("labels", "plain"):
        here = tmp_path / mode
        here.mkdir()
        files = {}
        for key in (*portable.EDGES, "daily", *(["labels-1962"] if mode == "labels" else [])):
            files[key] = store.saved(here / (key + ".npz"), dict(obs=np.zeros((2, 6))))
        runs[mode] = dict(files=files)
    first = stream.compare(tmp_path, runs, 2)
    reloaded = json.loads(resume.dump(runs))
    assert not first["bits_different"] and first == stream.compare(tmp_path, reloaded, 2)
    assert stream.compare(tmp_path, reloaded, 2)["zero_days"] == 0


def test_daily_assets_header_rejects_truncation_or_extra_bytes():
    import io

    import numpy as np

    from research.compact_physics.supply.receipts import daily_header

    f = io.BytesIO()
    np.save(f, np.zeros((365, 10), dtype="<f8"), allow_pickle=False)
    b = f.getvalue()
    daily_header(b)
    for damaged in (b[:-1], b + b"!"):
        with pytest.raises(ValueError, match="complete daily ledger"):
            daily_header(damaged)
