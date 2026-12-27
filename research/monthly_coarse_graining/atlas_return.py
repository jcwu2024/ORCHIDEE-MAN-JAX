"""Verify native-only D9 transfers on Windows, without loading an external pickle."""

import argparse
import json
import re
import shutil
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np

from . import atlas_data as data
from . import atlas_plan as plan
from . import atlas_remote as remote
from . import bridge_cold_audit as audit
from . import hybrid_run as h
from . import multisoil_common as common
from . import multisoil_restart as restart
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write

D6 = "6e7ccb78e01558fd06d41494190eb1cc89279f1249de1944a17e7d8bed679119"
LOCAL_PLAN = "1289ea93f97a7aa83caf0c76cbf0acd41d5040e19f37fdd7447c5bdb1167324e"
PLAN = "ebdf2dea102175d4973bcfce8bfcafdfdf05973e2deadacbd312b682f18ac693"
REV = "9c49397cbdf2ee7815b5949bc7ea4c60e514b576"
TAG = re.compile(r"probe-[1-9]|native-[0-3][0-9]")
PART = re.compile(r"[A-Za-z0-9][a-zA-Z0-9._-]*")


def papers(root, s, *, linux=False):
    p, deck = common.paper(root, s)
    for key in ("original", "used"):
        p[key] = Path(p[key]).as_posix()
    if linux:
        asset = b"/INPUTDIR_ZZ/PFT1860_mangr_025deg.nc"
        (source,) = (line for line in deck.splitlines() if line.startswith(b"VEGETATION_FILE = "))
        verify(source.endswith(asset) and deck.count(source) == 1, "unambiguous vegetation path")
        dest = b"VEGETATION_FILE = /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/data" + asset
        p["deck"] = common.sha(deck.replace(source, dest))
    return p


def remap(root):
    """Materialized JOB_PROTOCOL_OVERRIDES contains an absolute data path. Keep archived files unchanged."""
    remote.scope()
    folder = root / data.OUT / "remote"
    m = json.loads(plan.meta.checked(folder / "set1/plan.json", LOCAL_PLAN))
    for s, job in m["stations"].items():
        verify(job["paper"] == papers(root, s) and s in remote.SITES, "original packing")
        job["paper"] = papers(root, s, linux=True)
    verify(
        remote.digest(folder / "deck141-linux.txt") == m["stations"][remote.TRAIN[0]]["paper"]["deck"], "Linux readback"
    )
    target = folder / "set2"
    target.mkdir()
    write(target / "plan.json", m)
    print(remote.digest(target / "plan.json"))


def templates(root):
    """Same native template reader as the Windows cold entry. All three runtime restart flags remain NONE."""
    remote.scope()
    folder = root / data.OUT / "remote/set2"
    m = json.loads(plan.meta.checked(folder / "plan.json", PLAN))
    checks = {}
    files = [Path("configs/pft_catalogs/orchidee_man_paper_250919.json"), remote.CONFIG]
    with tarfile.open(folder / "start.tar.gz", "x:gz") as archive:
        for s, job in m["stations"].items():
            p = job["paper"]
            verify(s in remote.SITES and set(p["restart"].values()) == {"NONE"}, "approved cold entry")
            files.extend([Path(p["original"]), Path(p["used"])])
            for owner in ("driver", "sechiba", "stomate"):
                name = Path(p["original"]).parent / (owner + "_start.nc")
                archive.add(root / name, arcname=name.as_posix(), recursive=False)
                files.append(name)
    for f in files:
        checks[f.as_posix()] = remote.digest(root / f)
    verify(len(checks) == 202, "unique reference inputs")
    with (folder / "inputs.sha256").open("xb") as stream:
        stream.write("".join(f"{h}  {k}\n" for k, h in sorted(checks.items())).encode())
    print(
        remote.digest(folder / "start.tar.gz"),
        remote.digest(folder / "inputs.sha256"),
        (folder / "start.tar.gz").stat().st_size,
    )


def unpack(bundle, dest, pin):
    """Read through gzip, only to a new directory. No metadata, links, or special files."""
    verify(remote.digest(bundle) == pin and TAG.fullmatch(dest.name), "bundle identity")
    verify(not dest.exists() and not dest.is_symlink(), "occupied return")
    dest.mkdir()
    size = count = 0
    with tarfile.open(bundle, "r|gz") as archive:
        for entry in archive:
            parts = PurePosixPath(entry.name).parts
            count += 1
            size += entry.size
            verify(count <= 600 and size < 2**30 and 0 <= entry.size <= 24 * 2**20, "bundle bounds")
            verify(
                1 <= len(parts) <= 3
                and parts[0] == dest.name
                and all(PART.fullmatch(x) and not x.endswith(".") for x in parts),
                "relative entry",
            )
            target = dest.joinpath(*parts[1:])
            verify(target.resolve().is_relative_to(dest.resolve()) and not target.is_reserved(), "entry destination")
            if entry.isdir():
                if target != dest:
                    target.mkdir()
                continue
            verify(entry.isreg() and not entry.issparse() and target != dest, "regular entry only")
            with archive.extractfile(entry) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            verify(target.stat().st_size == entry.size, "truncated member")
    return count, size


def identity(root, directory, manifest_pin=PLAN):
    remote.scope()
    tag = directory.name
    verify(TAG.fullmatch(tag), "return name")
    probe = tag.startswith("probe")
    ix = 0 if probe else int(tag[-2:])
    station = remote.SITES[ix]
    m = json.loads(plan.meta.checked(root / data.OUT / "remote/set2/plan.json", manifest_pin))
    r, digest = store.sealed(directory)
    job = m["stations"][station]
    verify(
        r["job"] == job
        and r["plan"] == manifest_pin
        and r["site"] == station
        and job["paper"] == papers(root, station, linux=True)
        and job["index"] == ix
        and job["role"] == plan.ROWS[station]["role"]
        and job["njsc"] == plan.SITES[station]
        and r["mode"] == ("probe" if probe else "full")
        and r["commit"] == m["commit"] == REV
        and r["protocol"] == m["protocol"] == plan.PROTOCOL
        and m["split"] == plan.SPLIT_SHA
        and r["source"] == m["source"] == common.scripts(remote.SOURCES)
        and r["physics"] == m["physics"] == plan.meta.TREE,
        "remote version and scope",
    )
    e = r["runtime"]
    verify(
        e["platform"][0] == "Linux"
        and e["source_sha256"] == store.PACKAGE
        and e["packages"]["jax"] == "0.10.1"
        and e["backend"] == "cpu"
        and e["x64"]
        and not e["disable_jit"],
        "runtime",
    )
    allocation = r["allocation"]
    if probe:
        verify(not allocation and r["node"].startswith("ibtest"), "test node")
    else:
        verify(allocation["SLURM_ARRAY_TASK_ID"] == str(ix) and allocation["SLURM_CPUS_PER_TASK"] == "1", "array task")
    return r, digest, m


def trajectory(directory, r, m):
    job = r["job"]
    through = job["through"]
    prior = "-"
    result = []
    series = []
    verify(
        through == (1962 if job["index"] == 0 else 2010)
        and r["last_clock"] == (through - 1960) * 17520
        and set(r["years"]) == {str(y) for y in range(1961, through + 1)},
        "continuous physical horizon",
    )
    initial = 0.0
    for year in range(1961, through + 1):
        folder = directory / str(year)
        prior, meta, _ = restart.validate(folder, job["paper"], year, prior, job["njsc"])
        verify(
            prior == r["years"][str(year)]
            and meta["forcing_sha256"] == m["forcing"][str(year)]
            and meta["fields"] == list(h.FIELDS),
            "year identities",
        )
        daily = np.load(folder / "days.npy", allow_pickle=False)
        verify(daily.dtype == np.float64 and daily.shape == (365, 10), "daily schema")
        np.testing.assert_allclose(meta["initial"], initial, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(daily[0], [meta["first"][k] for k in h.FIELDS])
        check = h.audit(daily, meta["initial"])
        for k in ("closure", "sums", "endpoint"):
            np.testing.assert_allclose(
                list(check[k].values()), [meta[k][key] for key in check[k]], atol=1e-11, rtol=1e-12
            )
        verify(check["gpp_zeros"] == meta["gpp_zeros"], "zero mask")
        initial = daily[-1, 6]
        result.append(meta)
        series.append(daily)
    values = np.concatenate(series)
    np.testing.assert_array_equal(values[1:, 7], 0)
    h.audit(values, 0.0)
    return values, result


def bridge(root, records, days):
    """Only the common 141.0-075.0 CPU control, never a model label."""
    s = remote.TRAIN[0]
    path = root / plan.meta.BASE / "expand_837c9fb5" / "sites" / s / "native-01"
    local, _ = store.sealed(path, D6)
    proof = papers(root, s)
    prev = "-"
    original = []
    differing = {}
    for year, r in enumerate(records, 1961):
        p = path / str(year)
        prev, row, _ = restart.validate(p, proof, year, prev, plan.SITES[s])
        verify(
            prev == local["years"][str(year)]
            and r["co2"] == row["co2"]
            and r["forcing_sha256"] == row["forcing_sha256"],
            "Windows reference",
        )
        differing[str(year)] = [k for k, v in row["first_forcing"].items() if r["first_forcing"].get(k) != v]
        original.append(np.load(p / "days.npy", allow_pickle=False))
    local_days = np.concatenate(original)[: len(days)]
    difference = audit.ten(local_days, days)
    return dict(
        ten=difference,
        Windows=D6,
        first_forcing_hash_mismatches=differing,
        stock_abs=abs(days[-1, 2:4] - local_days[-1, 2:4]).tolist(),
    )


def check(root, tag, pin):
    data.active(root)
    verify(TAG.fullmatch(tag), "unknown archive")
    path = root / data.OUT / "remote"
    bundle = path / (tag + ".tar.gz")
    dest = path / tag
    count, size = unpack(bundle, dest, pin)
    r, token, m = identity(root, dest)
    result = dict(
        run=token,
        archive=pin,
        bytes=bundle.stat().st_size,
        entries=count,
        unpacked=size,
        site=r["site"],
        tag=tag,
        protocol=plan.PROTOCOL,
        seconds=r["wall_s"],
        cpu=r.get("child_cpu_s", 0.0) + r["supervisor"]["cpu_s"],
        peak_child_mib=r.get("child_peak_mib", 0.0),
        node=r["node"],
    )
    if r["mode"] == "probe":
        verify(
            remote.digest(dest / "used_run.def") == r["job"]["paper"]["deck"]
            and remote.digest(dest / "day1.pkl") == r["state"]
            and remote.digest(dest / "step1.pkl") == r["cold"]["first_half_hour_sha"]
            and r["fields"] == list(h.FIELDS)
            and r["forcing"]["forcing_sha256"] == m["forcing"]["1961"],
            "cold start",
        )
        days = np.asarray(r["daily"])[None]
        records = [r["forcing"]]
    else:
        days, records = trajectory(dest, r, m)
    result["carbon"] = h.audit(days, 0.0)
    if r["job"]["index"] == 0:
        result["control"] = bridge(root, records, days)
    result["days"] = len(days)
    write(path / (tag + ".checked.json"), result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--pin", required=True)
    a = parser.parse_args()
    check(a.root, a.tag, a.pin)
