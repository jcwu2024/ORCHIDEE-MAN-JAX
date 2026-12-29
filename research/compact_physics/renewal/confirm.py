"""One bounded native label comparison and a paired, nonempty snow handoff.

Free probes and paid checks use the same entry. The only long records read are
the three archived Compact trial headers and two native December predecessors.
Each worker makes an exclusive directory and re-reads it in a fresh process.
"""

import json
import os
import platform
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining.delivery_capture import verify

from .. import native_targets
from ..supply import quota, remote
from ..winter import column, forcing, native, run
from . import qualification, records, schedule, storm, windows

BASE = storm.BASE
OLD = "d56b3695e588e4f37d7ff1bf4ce1fd8f4bfab0c6"
PILOTS = ("cold", "previous", "shift089")
WORK = (("snow319",), ("snow329",), ("leaf221", "late"), ("full-shift089",))
LIMIT = 8400
COST = LIMIT * len(WORK)


def request(key):
    late = key in ("previous", "late")
    name = {"cold": "snow319", "previous": "leaf221", "late": "leaf221", "full-shift089": "shift089"}.get(key, key)
    return name, late, 13 if late else 2


def read_windows(folder, m, key):
    name, late, _ = request(key)
    expected = list(windows.PREVIOUS) if late else [1961, 1962]
    sample = key in PILOTS
    n = 29 if sample else 365
    verify(m["test_only"] == sample and m["ctrl_exact"] == (not sample), "observer test identity")
    verify(m["input"]["site"] == windows.SOURCES[name][0] and not m["input"]["intervention"], "scope")
    expected = expected[:1] if sample else expected
    verify(set(m["files"]) == {"native-" + str(y) for y in expected}, "native years")
    last = {}
    for y in expected:
        data = records.load(folder, m, "native-" + str(y))
        np.testing.assert_array_equal(data["clock"], (y - 1961) * 17520 + np.arange(1, n * 48 + 1))
        verify(
            data["days"].shape == (n, 10)
            and data["days"].dtype == np.float64
            and records.sha(data["days"].tobytes()) == m[str(y)]["watch"]["daily"]
            and all(data[k].shape == native_targets.shape(k, n) and data[k].dtype == np.float64 for k in cache.TARGETS),
            "window shape",
        )
        if not sample:
            verify(
                m[str(y)]["identical"] and not m[str(y)]["different"] and not m[str(y)]["delta"]["bits_different"],
                "observer control",
            )
        np.testing.assert_array_equal(data["obs"], data["days"][:, :6])
        np.testing.assert_array_equal(data["step_mc"][47::48], data["moisture"])
        np.testing.assert_array_equal(data["step_roots"][47::48], data["roots"])
        np.testing.assert_allclose(data["gpp"].reshape(n, 48).sum(1), data["obs"][:, 0], rtol=1e-13, atol=1e-13)
        for k in ("humrel", "qsurf"):
            if not late and last.get(k) is not None:
                np.testing.assert_array_equal(data[k][0, 0], last[k])
            out = data["exit_" + k]
            np.testing.assert_array_equal(data[k].ravel()[1:], out[:-1])
            np.testing.assert_array_equal(out[47::48], data["next_" + k])
            last[k] = out[-1]
        if y == 1961:
            verify(m["restart"]["clock"] == n * 48 and m["restart"]["state"] == m["1961"]["watch"]["end"], "restart")
            pkg.read_npz(folder / "restart.npz", m["restart"]["file"])
    if len(expected) == 2 and not late:
        verify(
            m["1961"]["watch"]["end"] == m["1962"]["watch"]["initial"] == m["1962"]["plain"]["initial"], "native carry"
        )


def check(folder, code, key):
    seal = (folder / "receipt").read_text().strip()
    m = records.data(folder / "run.json", seal)
    verify(
        m["code"] == code and m["arm"] == key and not m["release"] and m["finished"] and m["folder"] == str(folder),
        "trial",
    )
    if key in ("shift089", "full-shift089"):
        storm.load(folder, code, key)
        verify(m["input"]["repeat_d11"] and m["storm_input"]["last"] == m["storm_input"]["previous"], "different donor")
        if key == "shift089":
            z = pkg.read_npz(folder / "window.npz", m["files"]["window"])
            j = 17520 - storm.WINDOW[0]
            verify(
                z["snow_mass"][j] == z["previous_snow"][j + 1] > 0 and np.all(z["snowdz"][j] > 0), "no residual stock"
            )
            np.testing.assert_array_equal(z["snowdz"][j], z["previous_snowdz"][j + 1])
    else:
        read_windows(folder, m, key)
    print("reread", key, seal, flush=True)
    return m, seal


def preflight(home, code):
    pins = {}
    for key in PILOTS:
        m, pins[key] = check(home / key, code, key)
        verify(
            m["job"] is None and m["host"].split(".")[0] in ("ibtest01", "ibtest02", "ibtest03", "ibtest04"),
            "sample host",
        )
    return dict(code=code, room=home.name, pins=pins, executed=OLD, release=False, pilots_only=True)


def anchor(name, log):
    site, token = windows.SOURCES[name]
    path = BASE / "probes-01/train" / site
    m, pin = records.read(path, OLD, site, "probes", tables=False)
    verify(
        pin == token
        and m["job"] == "17784817"
        and m["status"] == "complete"
        and m["witness"]["read_ok"]
        and m["witness"]["unchanged"]
        and not m["witness"]["vs_panel"]["bits_different"],
        "missing sample",
    )
    if name == "leaf221":
        verify(set(m["late"]) == {"1968", "1973"} and all(z["exact"] for z in m["late"].values()), "leaf replay")
    qualification.identity(m["input"], json.loads(records.encode(log["input"])))
    for i, row in enumerate(json.loads(records.encode(log["january"]))):
        verify(all(m["input"]["weather"][i][k] == v for k, v in row.items()), "first forcing")
    log["compact_trial"] = pin


def run_case(folder, code, key, pilot, charged):
    name, late, years = request(key)
    sample = key in PILOTS
    folder.mkdir()
    m = dict(
        code=code,
        arm=key,
        job=os.getenv("SLURM_JOB_ID"),
        host=platform.node(),
        folder=str(folder),
        input={},
        files={},
        charged_or_reserved_before=charged,
        release=False,
        finished=False,
    )
    t, cpu = time.perf_counter(), time.process_time()
    try:
        m["capacity"] = quota.capture(folder, 1680 if sample else LIMIT + 480, paired=True)
        m["runtime"] = remote.environment()
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            shift = name == "shift089"
            with forcing.bind(name, Path(tmp), m["input"], years=years, repeat_d11=shift) as (start, days, ctx):
                m["january"] = start["january"]
                m["prepared_s"] = time.perf_counter() - t
                print("verified forcing", key, years, m["prepared_s"], flush=True)
                if shift:
                    storm.temperature(days, m)
                    if sample:
                        column.experiment(name, folder, start, days, m)
                    else:
                        cm, _ = check(pilot / name, code, name)
                        verify(
                            records.encode(cm["input"]) == records.encode(m["input"])
                            and records.encode(cm["january"]) == records.encode(m["january"]),
                            "different storm",
                        )
                        native.full(folder, ctx, days, m)
                else:
                    anchor(name, m)
                    windows.measure(folder, ctx, days, m, late=late, sample=sample)
        m["finished"] = True
    except Exception:
        m["failure"] = traceback.format_exc()
        raise
    finally:
        import resource

        m.update(
            wall_s=time.perf_counter() - t,
            cpu_s=time.process_time() - cpu,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        token = records.write(folder / "run.json", run.encode(m))
        if m["finished"]:
            records.write(folder / "receipt", (token + "\n").encode())
        print("end", key, m["finished"], token, m["wall_s"], m["rss_kib"], flush=True)


def verify_roles(label, key, rank, before):
    trial = bool(re.fullmatch(r"window-test-0[1-3]", label))
    verify(0 <= before <= schedule.BUDGET - (0 if trial else COST), "allocation ceiling")
    if trial:
        verify(rank == 0 and key in (*PILOTS, "proof"), "preflight scope")
    else:
        verify(label == "window-01" and 0 <= rank < len(WORK) and key in WORK[rank], "research scope")
    return trial


def main(args):
    mode, code, label, before, proof, key = args
    job = os.getenv("SLURM_JOB_ID")
    rank = int(os.getenv("SLURM_PROCID", "0"))
    verify(
        mode in ("run", "read")
        and re.fullmatch("[a-f0-9]{40}", code)
        and BASE.resolve(strict=True) == BASE
        and len(os.sched_getaffinity(0)) == 1
        and Path.cwd() == Path(__file__).resolve().parents[3],
        "execution",
    )
    test = verify_roles(label, key, rank, int(before))
    home = BASE / label
    verify(home.resolve(strict=True) == home, "directory")
    if test:
        verify(not job and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0]) and proof == "free", "test only")
        if key == "proof":
            verify(mode == "read", "no action")
            info = preflight(home, code)
            print("proof", records.write(home / "proof.json", records.encode(info)), flush=True)
            return
        pilot = home
    else:
        verify(
            job and job.isdigit() and os.getenv("SLURM_JOB_PARTITION") == "cnall" and os.getenv("SLURM_NTASKS") == "4",
            "job",
        )
        info = records.data(BASE / ("proof-" + label + ".json"), proof)
        verify(re.fullmatch("window-test-0[1-3]", info["room"]), "sample")
        pilot = BASE / info["room"]
        verify(info == preflight(pilot, code), "pilot changed")
    if mode == "run":
        run_case(home / key, code, key, pilot, int(before))
    else:
        m, _ = check(home / key, code, key)
        verify(m["job"] == job and m["charged_or_reserved_before"] == int(before), "allocation")


if __name__ == "__main__":
    main(sys.argv[1:])
