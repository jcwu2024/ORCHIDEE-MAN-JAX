"""Portable numeric training inputs and atomic state for the D3 continuation."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from .delivery_capture import verify

FORMAT = 1
HERE = Path(__file__).resolve().parent
MEM_MIB = 2**20


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, item):
    raw = (json.dumps(item, indent=2, allow_nan=False) + "\n").encode("ascii")
    with NamedTemporaryFile(dir=path.parent, prefix="." + path.name + "-", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(raw)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def manifest(folder, kind, expected=None):
    path = folder / "manifest.json"
    pin = digest(path)
    verify(pin == (folder / "sha256.txt").read_text("ascii").strip(), f"{kind} manifest changed")
    verify(expected is None or pin == expected, f"{kind} manifest digest")
    item = read_json(path)
    verify(item["format"] == FORMAT and item["kind"] == kind, f"{kind} archive format")
    return item, pin


def publish(folder, kind, item):
    path = folder / "manifest.json"
    verify(not path.exists(), "already published")
    write_json(path, dict(format=FORMAT, kind=kind, **item))
    pin = digest(path)
    (folder / "sha256.txt").write_text(pin + "\n", encoding="ascii")
    return pin


def numeric(path, expected):
    import numpy as np

    verify(digest(path) == expected, f"archive changed: {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        verify(len(set(archive.files)) == len(archive.files), f"duplicate arrays: {path.name}")
        return dict(archive)


def fields_at(fields, prefix, fields_type):
    values = {name[len(prefix) :]: value for name, value in fields.items() if name.startswith(prefix)}
    verify(values.keys() == set(fields_type._fields), f"wrong fields: {prefix}")
    return fields_type(**values)


class Teacher:
    """Read one sample at a time from shared site drivers and independent arm targets."""

    def __init__(self, folder, expected=None):
        self.folder = folder
        self.info, self.pin = manifest(folder, "teacher", expected)
        self.sites = self.info["sites"]
        self.checked = {}

    def checked_path(self, filename, seal):
        verify(Path(filename).name == filename and filename.endswith(".npz"), "invalid shard filename")
        path = self.folder / filename
        stat = path.stat()
        token = (stat.st_size, stat.st_mtime_ns, stat.st_ino, seal)
        if self.checked.get(path) != token:
            verify(digest(path) == seal, f"shard changed: {filename}")
            self.checked[path] = token
        return path

    def inputs(self, site, arm):
        import numpy as np

        from . import compact_package
        from .compact_driver import Atmosphere, Days
        from .daily_boundary import Fields
        from .daily_joint import Target

        spec = self.sites[site]
        verify(arm in spec["arms"], "arm outside teacher archive")
        forcing = self.checked_path(spec["forcing_file"], spec["forcing"])
        targets = self.checked_path(spec["target_file"], spec["targets"])
        with np.load(forcing, allow_pickle=False) as data:
            verify(len(data.files) == len(set(data.files)), "duplicate forcing arrays")
            weather = dict(data)
        base = compact_package.rebuild({k: v for k, v in weather.items() if not k.startswith("days.")})
        verify(set(base) == {"site", "column", "seed"}, "initial-state schema")
        air = fields_at(weather, "days.air.", Atmosphere)
        days = Days(air, *(weather["days." + name] for name in Days._fields[1:]))
        prefix = arm + "."
        with np.load(targets, allow_pickle=False) as data:
            verify(len(data.files) == len(set(data.files)), "duplicate target arrays")
            labels = {k[len(prefix) :]: data[k] for k in data.files if k.startswith(prefix)}
        end = fields_at(labels, "target.end.", Fields)
        target = Target(labels["target.obs"], end, labels["target.moisture"], labels["target.roots"])
        params = labels["params"]
        n = 365 * (spec["last"] - 1960)
        verify(
            n in (6 * 365, 35 * 365)
            and params.shape == (4,)
            and params.dtype == np.float64
            and params.min() > 0
            and int(base["column"].clock) == 0
            and not base["column"].plant.carbon.any()
            and base["seed"].shape == (21,)
            and target.obs.shape == (n, 6),
            "cold origin or training cutoff",
        )
        np.testing.assert_array_equal(days.end_clock, 48 * np.arange(1, n + 1))
        np.testing.assert_array_equal(days.new_year, np.arange(n) % 365 == 0)
        return base["site"], base["column"], params, base["seed"], days, target


def configure(backend, cpu, threads, cache=None):
    import psutil

    process = psutil.Process()
    eligible = process.cpu_affinity()
    verify(threads > 0 and threads <= len(eligible), "invalid thread count for allocated CPU affinity")
    if cpu is not None:
        verify(threads == 1 and cpu in eligible, "explicit CPU must be one allocated logical core")
        process.cpu_affinity([cpu])
    else:
        process.cpu_affinity(eligible[:threads])
    verify(len(process.cpu_affinity()) == threads, "affinity does not match requested CPU count")
    os.environ.update(
        JAX_PLATFORMS="cpu" if backend == "cpu" else "cuda",
        JAX_ENABLE_X64="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS=str(threads),
    )
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["JAX_COMPILATION_CACHE_DIR"] = str(cache.resolve())
    return process


def peak_mib(process):
    if os.name == "nt":
        return process.memory_info().peak_wset / MEM_MIB
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (MEM_MIB if sys.platform == "darwin" else 1024)


@contextmanager
def locked(folder):
    """Permit one writer for an output directory, with OS release on interruption."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".writer.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
