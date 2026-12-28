"""Archive metadata and synthetic bytes only."""

import io
import tarfile
from pathlib import Path

import numpy as np
import pytest

from research.monthly_coarse_graining import succession_receive as rx
from research.monthly_coarse_graining import succession_restore as check


def test_bounded_transfer():
    common = ("check-01", ["17700000"], "a" * 64, "cln01")
    cmd = rx.command("m96-F3", *common)
    assert cmd[-2] == "test03" and "/m96-F3/fit/release/complete.json" in cmd[-1] and "exec tar -cf -" in cmd[-1]
    assert not any(k in cmd[-1] for k in ("teacher", "/jit", "cln02", "..", "/run-01/m96-F2"))
    for group, jobs in (("preflight", ["9"]), ("results", ["x"]), ("m96-X", ["9"]), ("intraday-F3", ["1", "1"])):
        with pytest.raises(ValueError):
            rx.requested(group, "check-01", jobs)
    with pytest.raises(ValueError):
        rx.command("m96-F3", "check-01", ["1"], "b" * 64 + ";", "cln01")


def test_recovered_state():
    def data(variance):
        x = io.BytesIO()
        np.savez(x, leaf0=np.ones(2), leaf1=np.int32(14), leaf2=np.ones(2), leaf3=variance)
        return x.getvalue()

    raw = data(np.ones(2))
    assert check.flat_state(raw, 14, 2)["leaves"] == 4
    for given, step, n in ((raw, 13, 2), (raw, 14, 3), (data(np.zeros(1)), 14, 2), (data(np.full(2, np.nan)), 14, 2)):
        with pytest.raises(ValueError):
            check.flat_state(given, step, n)


def packet(path, extra=None):
    with tarfile.open(path, "w") as z:
        for key in ("fit", "eval"):
            t = tarfile.TarInfo(rx.RUN + "m96-F2/" + key + "/release/complete.json")
            t.size = 2
            z.addfile(t, io.BytesIO(b"{}"))
        if extra:
            z.addfile(extra)


def test_members(tmp_path: Path):
    path = tmp_path / "test.tar"
    packet(path)
    args = path, "m96-F2", "check-01", ["1"], "b" * 64
    assert len(rx.inspect(*args)) == 2
    for name in (
        "../x",
        "./x",
        "/x",
        "M96-F2/../x",
        "m96-F2/fit/release/complete.json",
        "m96-F2/EVAL/RELEASE/COMPLETE.JSON",
        "m96-F2/../m96-F3/test",
        "m96-F3/fit",
    ):
        packet(path, tarfile.TarInfo(rx.RUN + name))
        with pytest.raises(ValueError):
            rx.inspect(*args)
    link = tarfile.TarInfo(rx.RUN + "m96-F2/fit/link")
    link.type = tarfile.SYMTYPE
    link.linkname = "run.json"
    packet(path, link)
    with pytest.raises(ValueError):
        rx.inspect(*args)
