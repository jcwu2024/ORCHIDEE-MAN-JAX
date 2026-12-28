"""Copy only signed D9/D10 controls needed to initialize, compare and score D11."""

import argparse
import io
import tarfile
from pathlib import Path

from . import canopy_data as data
from . import forge_pool as pool
from .delivery_capture import verify


def files(root):
    def receipt(folder, pin):
        row = data.sealed(root / folder, pin)
        yield folder / "run.json"
        yield folder / "complete.json"
        return row

    release = data.manifest()
    yield from receipt(pool.OUT / "data", release["pins"]["data"])
    scores = yield from receipt(pool.OUT / "scores", release["pins"]["scores"])
    key = "scores/D9-007-01"
    old = yield from receipt(data.ATLAS / key, pool.history()["pins"][key])
    verify(set(old["rows"]) == set(data.plan.DEV), "development scope")
    for arm in pool.ARMS:
        for stage in ("J", "F"):
            d = pool.OUT / "fit" / arm / stage
            pilot = stage == "F"
            name = arm + "-" + stage
            r = yield from receipt(d / "probe" if pilot else d, release["fit"][name])
            number = 1 if pilot else 91
            verify(r["step"] == r["batches"] == number and r["pilot"] == pilot, "unmatched D10 endpoint")
            verify(r["config"]["order"] == pool.groups(stage)[1], "D10 group order")
            b = d / f"batch-{number:03}"
            q = yield from receipt(b, r["last"])
            verify(q["batch"] == number and q["config"] == r["config"] and q["step"] == number, "batch link")
            data.checked(root / b / "state.npz", q["state"])
            yield b / "state.npz"
        name = arm + "-J"
        d = pool.OUT / "eval" / name
        r = yield from receipt(d, scores["inputs"][name])
        verify(set(r["sites"]) == set(data.plan.DEV) and r["binding"]["endpoint"] == release["fit"][name], "J scope")
        for s in data.plan.DEV:
            q = yield from receipt(d / s, r["sites"][s])
            verify(q["binding"] == r["binding"] and q["site"] == s, "D10 forecast link")
            for mode, run in q["modes"].items():
                verify(mode in ("strict", "signed"), "forecast mode")
                if "digest" in run:
                    path = d / s / (mode + ".npz")
                    data.checked(root / path, run["digest"])
                    yield path


def export(root, output):
    data.plan.registered()
    entries = {}
    with tarfile.open(output, "x", format=tarfile.USTAR_FORMAT) as tar:
        for path in files(root):
            field = path.as_posix()
            verify(field not in entries and not path.is_absolute() and ".." not in path.parts, "archive path")
            payload = (root / path).read_bytes()
            member = tarfile.TarInfo(field)
            member.size, member.mode = len(payload), 0o400
            entries[field] = data.hashlib.sha256(payload).hexdigest()
            tar.addfile(member, io.BytesIO(payload))
    with tarfile.open(output, "r") as tar:
        readback = {p.name: data.hashlib.sha256(tar.extractfile(p).read()).hexdigest() for p in tar}
    verify(readback == entries, "controls readback")
    print(pool.digest(output), output.stat().st_size, len(entries), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.dest)
