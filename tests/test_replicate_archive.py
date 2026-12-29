"""No network or model calls. Reject cross-campaign archives, incomplete stages and unsafe names."""

import io
import tarfile

import pytest

from research.monthly_coarse_graining import replicate_receive as rx
from research.monthly_coarse_graining import replicate_restore as restore


def test_pretraining_summary_preserves_cluster_reduce_order():
    # NumPy 2.2.6, float(np.mean((np.arange(18150)%7+1.)/7)).hex() on test03.
    # The 2.4.6 unbuffered mean of the same vector is one ULP smaller.
    slots = [
        dict(
            updated=True,
            attempted=True,
            begin=365 * k + 1,
            end=365 * (k + 1),
            loss=[((j * 50 + k) % 7 + 1) / 7 for j in range(363)],
        )
        for k in range(50)
    ]
    row = dict(
        sites=list(range(363)),
        records=slots,
        batch=1,
        updates=50,
        wall_s=0.0,
        cpu_s=0.0,
        read_s=0.0,
        peak={"peak_mib": 0.0},
    )
    totals = restore.training_summary([row], "2.2.6")
    assert totals["mean_loss"].hex() == "0x1.248f30d495f61p-1"
    assert totals["full_update"] == 363 and totals["station_days"] == 18150 * 365
    assert totals["step"] == totals["opportunities"] == 50


def test_archive_groups():
    assert len(rx.EPOCHS) == 24
    assert list(rx.EPOCHS.values()).count(("extend", 43, "m96", "F4")) == 1
    a = rx.command("s17-m96-P", "check-01", ["10"], "1" * 64, "cln01")
    assert a[-2] == "test03" and "/seeds-01/s17-m96-P/" in a[-1]
    assert "eval/release" not in a[-1] and "fit/release" in a[-1]
    b = rx.command("s43-intraday-F4", "check-01", ["11"], "2" * 64, "cln02")
    assert "eval/release" in b[-1] and "extend-01" in b[-1] and any("ProxyCommand=" in k for k in b)
    for group in ("s43-m96-F3", "s71-m96-F4", "s17-intraday-S"):
        with pytest.raises(ValueError):
            rx.paths(group, "check-01", ["2"])
    for s in ("../file", "/outside", "a:foo", rx.OUT + "jit/foo", rx.OUT + "seeds-01/outcome-0.json/../x"):
        with pytest.raises(ValueError):
            rx.layout(s, [], "results")
    rx.layout(rx.OUT + "seeds-01/s71-intraday-J-eval-123.log", [], "results")


def test_unfinished_and_aliased_archives(tmp_path):
    for label in ("s71-intraday-F3", "s43-m96-F4", "s17-m96-P"):
        dest = tmp_path / (label + ".tar")
        (path,) = rx.paths(label, "check-01", ["123"])
        with tarfile.open(dest, "w") as t:
            info = tarfile.TarInfo(path + "/fit/release/complete.json")
            info.size = 1
            t.addfile(info, io.BytesIO(b"x"))
        if label.endswith("-P"):
            assert len(rx.inspect(dest, label, "check-01", ["123"], "a" * 64)) == 1
        else:
            with pytest.raises(ValueError, match="unfinished"):
                rx.inspect(dest, label, "check-01", ["123"], "a" * 64)
        with tarfile.open(dest, "a") as t:
            info = tarfile.TarInfo(path + "/fit/unsafe")
            info.type = tarfile.SYMTYPE
            info.linkname = "../file"
            t.addfile(info)
        with pytest.raises(ValueError, match="unsafe"):
            rx.inspect(dest, label, "check-01", ["123"], "a" * 64)
