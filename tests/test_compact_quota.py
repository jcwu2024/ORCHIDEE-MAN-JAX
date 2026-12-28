"""Short, synthetic Lustre receipts with the same columns as the cluster. No network or solver calls."""

from types import SimpleNamespace

import pytest

from research.compact_physics.supply import quota, remote

OBS = 1798451870
KIB = "25403617732* 25000000000 0 3d1h21m5s"
FILES = "9241261 10000000 0 -"
DEFAULTS = b"Block grace time: 2w; Inode grace time: 2w\n"


def raw(kib=KIB, entries=FILES):
    return (f"Disk quotas for usr liwei (uid 10341):\n  {quota.HEADER}\n{quota.RT}\n   {kib} {entries}\n").encode()


def check(kib=KIB, entries=FILES, *, now=OBS, defaults=DEFAULTS, **changed):
    disk = dict(f_bavail=2**19, f_frsize=4096, f_files=10000, f_favail=2000)
    data = raw(kib, entries)
    snap = quota.snapshot(data, OBS, defaults)
    return quota.capacity(snap, data, now=now, horizon=900, disk=SimpleNamespace(**{**disk, **changed}))


def test_live_grace_does_not_turn_soft_into_hard():
    result = check()
    assert result["kib"]["expires_utc"] == "2026-12-31T11:18:55Z"
    assert result["kib"]["projected"] == 25403617732 + 2 * 2**20
    assert result["kib"]["hard_available"] is None
    assert result["entries"]["expires_epoch"] is None
    assert result["entries"]["physical_available"] == 2000
    assert check("10 0 0 -", "1100* 1000 3100 1h")["entries"]["hard_available"] == 2000
    assert check("0 0 2097152 -", "1 10 0 -")["kib"]["hard_available"] == 2097152
    assert check("2* 1 0 16m", "12* 10 0 2h")["entries"]["expires_epoch"] == OBS + 7200


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        (dict(kib="2* 1 0 none"), "grace kib"),
        (dict(kib="2* 1 0 0s"), "grace kib"),
        (dict(kib="2 1 0 -"), "grace kib"),
        (dict(kib="2* 1 0 16m", now=OBS + 60), "grace kib"),
        (dict(kib="2* 1 2097153 1d"), "hard kib"),
        (dict(kib="1 0 2097152 -"), "hard kib"),
        (dict(entries="10* 9 0 expired"), "grace entries"),
        (dict(entries="10* 9 0 3m"), "grace entries"),
        (dict(entries="10* 9 2009 7d"), "hard entries"),
        (dict(entries="5 10 0 -", defaults=b"Block grace time: 2w; Inode grace time: 0s\n"), "crossing entries"),
        (dict(f_bavail=2**19 - 1), "filesystem kib"),
        (dict(f_favail=1999), "filesystem entries"),
        (dict(f_files=0), "unknown filesystem"),
        (dict(now=OBS - 1), "future"),
        (dict(now=OBS + 121), "stale"),
        (dict(kib="2* 1 0 3days"), "unknown Lustre"),
    ],
)
def test_limits_are_independent(updates, reason):
    with pytest.raises(ValueError, match=reason):
        check(**updates)


def test_require_raw_report_and_reject_edits():
    data = raw()
    report = quota.snapshot(data, OBS, DEFAULTS)
    for changed in (data.replace(b"liwei", b"other"), data.replace(b"kbytes", b"Mbytes"), data + b"warning\n"):
        with pytest.raises(ValueError):
            quota.snapshot(changed, OBS, DEFAULTS)
    for edit in ({"grace_active": False}, {"kib": dict(report["kib"], hard=50000)}, {"project_budget": {}}):
        with pytest.raises(ValueError, match="raw evidence"):
            quota.authenticate({**report, **edit}, data)
    with pytest.raises(ValueError, match="raw evidence"):
        quota.authenticate(report, data + b"\n")


def test_fresh_quota_on_each_invocation_and_real_write(tmp_path, monkeypatch):
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return DEFAULTS if "-t" in cmd else data

    data = raw()
    monkeypatch.setattr(quota.subprocess, "check_output", run)
    monkeypatch.setattr(
        quota.os,
        "statvfs",
        lambda path: SimpleNamespace(f_bavail=2**20, f_frsize=4096, f_files=9999, f_favail=5000),
        raising=False,
    )
    pin = quota.capture(tmp_path, 1200)
    assert (tmp_path / ("quota-" + quota.digest(data) + ".txt")).read_bytes() == data
    remote.capacity(tmp_path, pin, "check")
    data = raw(entries="10001* 10000 0 none")
    with pytest.raises(ValueError, match="grace entries"):
        remote.capacity(tmp_path, pin, "worker")
    assert seen.count(quota.COMMAND) == 3
    assert (tmp_path / ("quota-" + quota.digest(data) + ".txt")).read_bytes() == data

    def denied(*args):
        raise OSError("write denied")

    monkeypatch.setattr(quota.os, "link", denied)
    with pytest.raises(OSError, match="write denied"):
        remote.capacity(tmp_path, pin, "sample")


def test_deployment_needs_room_in_addition_to_the_run():
    data = raw(kib="1 0 3145728 -")
    disk = SimpleNamespace(f_bavail=2**22, f_frsize=4096, f_favail=9000, f_files=9001)
    normal = quota.snapshot(data, OBS, DEFAULTS)
    quota.capacity(normal, data, now=OBS, horizon=1200, disk=disk)
    before = quota.snapshot(data, OBS, DEFAULTS, prepare=True)
    with pytest.raises(ValueError, match="hard kib"):
        quota.capacity(before, data, now=OBS, horizon=1800, disk=disk)
    with pytest.raises(ValueError, match="raw evidence"):
        quota.authenticate({**before, "project_budget": normal["project_budget"]}, data)
