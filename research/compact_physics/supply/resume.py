"""Site-level transactions. No recycling of an incomplete scientific trajectory."""

import json
import os
import traceback
import uuid
from contextlib import contextmanager

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import portable as port


def number(v):
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v).__name__)


def dump(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, default=number, indent=2) + "\n").encode()


def write(path, data):
    """Publish last. A partial write or crash never yields a valid marker."""
    raw = dump(data)
    tmp = path.with_name("." + path.name + "-" + uuid.uuid4().hex)
    with tmp.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    verify(tmp.read_bytes() == raw, "receipt readback")
    os.link(tmp, path)
    tmp.unlink()
    return sha(raw)


def unchanged(folder, identity):
    """Verify all products, including hashes and lengths, before declaring any site reusable."""
    if not folder.exists():
        return None
    verify(folder.is_dir() and not folder.is_symlink(), "unsafe station directory")
    markers = []
    for a in sorted(folder.glob("attempt-*")):
        verify(not a.is_symlink() and a.is_dir(), "unsafe attempt")
        if (a / "start.json").is_file():
            verify((a / "start.json").read_bytes() == dump(identity), "different attempt identity")
        if (a / "complete.json").exists():
            markers.append(a)
    verify(len(markers) <= 1, "duplicate completions")
    if not markers:
        return None
    a = markers[0]
    verify(
        not (a / "failure.json").exists() and (a / "start.json").read_bytes() == dump(identity), "ambiguous completion"
    )
    token = json.loads((a / "complete.json").read_bytes())
    pin = token["report"]
    verify(token == {"report": pin} and len(pin) == 64, "invalid marker")
    report = json.loads(port.decode(a / "run.json", pin))
    home = a / "result"
    verify(
        report["identity"] == identity
        and not home.is_symlink()
        and report["manifest"]
        and report["manifest"] == port.manifest(home),
        "changed result",
    )
    return a, pin, report


@contextmanager
def locked(folder):
    """POSIX process lock on Explore. Synthetic unit tests also exercise the transaction on Windows."""
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / ".lock"
    verify(not folder.is_symlink() and not path.is_symlink(), "unsafe lock")
    with path.open("a+b") as f:
        if os.name == "posix":
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def transact(folder, identity, work, *, require_existing=False):
    """A failed site retains its own attempt. A retry starts at clock zero in a fresh one."""
    with locked(folder):
        old = unchanged(folder, identity)
        if old:
            return (*old, True)
        verify(not require_existing, "missing preflight result")
        attempt = folder / ("attempt-" + uuid.uuid4().hex)
        attempt.mkdir()
        write(attempt / "start.json", identity)
        home = attempt / "result"
        report = dict(identity=identity, training_ready=False, production=False)
        try:
            work(home, report)
            report["manifest"] = port.manifest(home)
            verify(bool(report["manifest"]), "empty output")
            pin = write(attempt / "run.json", report)
            write(attempt / "complete.json", dict(report=pin))
        except Exception:
            if not (attempt / "complete.json").exists():
                last = {k: v["calls"][-1]["clock"] if v.get("calls") else 0 for k, v in report.get("runs", {}).items()}
                write(
                    attempt / "failure.json",
                    dict(
                        identity=identity,
                        phase=report.get("phase", "setup"),
                        last_successful_call=last,
                        error=traceback.format_exc(),
                    ),
                )
            raise
        return (*unchanged(folder, identity), False)
