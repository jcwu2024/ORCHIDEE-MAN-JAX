"""Partition-guarded synthetic inversion and independent physical replay.

The backend interface is ``name``, ``sources``, ``provenance(folder, step)``
for development, constructor ``(folder, ck)`` and
``prepare(case, days) -> (callable, timings)``. The callable returns the
same ``((observations, Jacobian), timing)`` contract as daily_inverse.candidate.
Executable caches contain no site data; every call supplies the current site.
"""

import argparse
import json
import os
import threading
import time
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import compact_package as package
from . import daily_fit as fit
from . import daily_inverse as inverse
from . import shared_assess as assess
from . import shared_data as data
from .compact_run import ENV, OBS, PARAMS, compile_checked, execute, interval
from .daily_labels import ARMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(assess.SOURCES + inverse.MODEL_FILES + ("shared_inverse",)))
CALIBRATION_DAYS = 1095
CHECK_DAYS = 2190
LIMIT_MIB = 2560


def available_virtual():
    """Available system commit in bytes, checked before starting work."""
    if os.name != "nt":
        return psutil.virtual_memory().available
    import ctypes
    from ctypes import wintypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.DWORD),
            ("load", wintypes.DWORD),
            ("total_physical", ctypes.c_ulonglong),
            ("available_physical", ctypes.c_ulonglong),
            ("total_pagefile", ctypes.c_ulonglong),
            ("available_pagefile", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("available_virtual", ctypes.c_ulonglong),
            ("available_extended", ctypes.c_ulonglong),
        ]

    state = MemoryStatus()
    state.length = ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(state.available_pagefile)


def memory_watch(proc, output, limit_mib=LIMIT_MIB):
    """Stop before exceeding the resident-memory budget and leave a marker."""

    def monitor():
        while True:
            rss = proc.memory_info().rss
            if rss >= (limit_mib - 128) * 2**20:
                write(output / "memory-limit.json", dict(rss_mib=rss / 2**20, limit_mib=limit_mib))
                os._exit(88)
            time.sleep(0.2)

    threading.Thread(target=monitor, daemon=True).start()


def signature(values):
    import jax

    leaves, tree = jax.tree.flatten(values)
    return str(tree), tuple(
        (np.shape(x), np.dtype(x.dtype if hasattr(x, "dtype") else np.asarray(x).dtype).str) for x in leaves
    )


class Executables:
    """Cache checked executables by function and abstract inputs, not values."""

    def __init__(self):
        self.items = {}

    def get(self, key, function, *values):
        cache_key = (key, signature(values))
        if cache_key in self.items:
            return self.items[cache_key], dict(reused=True)
        executable, build = compile_checked(function, *values)
        self.items[cache_key] = executable
        return executable, dict(reused=False, **build)


class Daily:
    name = assess.Daily.name
    sources = assess.Daily.sources

    @staticmethod
    def provenance(folder, step):
        return fit.load_fit(folder, step)[2]

    def __init__(self, folder, ck):
        self.p, self.norm, loaded = fit.load_fit(folder, ck["step"])
        verify(loaded == ck, "weight provenance")
        self.cache = Executables()

    def prepare(self, case, days):
        import jax

        from . import daily_reduced as model

        def prepare(p, norm, state, weather):
            return model.begin(p, state), model.encode(p, norm, weather)

        args = jax.block_until_ready(jax.device_put((self.p, self.norm, case.state, days)))
        prep, prep_build = self.cache.get("prepare", prepare, *args)
        (initial, encoded), prep_time = execute(prep, *args)
        values = jax.block_until_ready(jax.device_put((case.site, initial, case.params, encoded, self.p, self.norm)))
        q0 = np.ones(4)
        exe, build = self.cache.get("inverse", inverse.matrix(inverse.daily), q0, *values)

        def call(q):
            return execute(exe, q, *values)

        return call, dict(weather_build=prep_build, weather=prep_time, inverse_build=build)


def development_case(root, site, ident, physics):
    compact = root / "outputs/research/monthly_coarse_graining/compact_20261219"
    values, origin, met = package.load(compact / "cases" / site, ident, physics)
    static, state, params, days, _, _ = values
    days = interval(days, int(state.clock), 0, CHECK_DAYS)
    return data.Case(static, state, params, days, origin), compact / "daily/long" / site, met


def development_reference(folder, case, name):
    z, proof = fit.labels(folder, case.origin, name, case.days)
    np.testing.assert_array_equal(proof["parameters"], case.params * np.asarray(ARMS[name]))
    return z, proof


def panel_reference(folder, row, case, name):
    params, z = data.reference(folder, row, case, name)
    return z, dict(report=row["report"], daily=row["arms"][name], name=name, parameters=params.tolist())


def expected_tags(arms, noise):
    return [f"{arm}-noise{n:g}" for arm in arms for n in noise]


def save_replay(path, fields):
    """Adopt an identical orphan after interruption, never overwrite evidence."""
    if not path.exists():
        return package.save_npz(path, fields)
    digest = sha(path.read_bytes())
    existing = package.read_npz(path, digest)
    verify(set(existing) == set(fields), "orphan replay schema")
    for name, value in fields.items():
        np.testing.assert_array_equal(existing[name], value)
    return digest


def summary(roster, entries, tags):
    counts = dict(
        scheduled=len(roster["rows"]),
        admitted=0,
        physical_unavailable=0,
        complete_sites=0,
        successful_experiments=0,
        attempted_experiments=0,
        expected_experiments=0,
    )
    for row in roster["rows"]:
        entry = entries.get(row["site"], {})
        if row["status"] != "admitted":
            counts["physical_unavailable"] += 1
            continue
        counts["admitted"] += 1
        counts["expected_experiments"] += len(tags)
        results = entry.get("results", {})
        counts["attempted_experiments"] += sum(tag in results for tag in tags)
        successes = sum(results.get(tag, {}).get("status") == "ok" for tag in tags)
        counts["successful_experiments"] += successes
        counts["complete_sites"] += successes == len(tags)
    return counts


def run(args, backend=Daily):
    start, cpu = perf_counter(), process_time()
    verify(available_virtual() > 9 * 2**30, "less than 9 GiB available system commit")
    proc, ident = runtime(args)
    import jax
    import scipy

    verify(
        all(
            os.environ.get(k) == "1"
            for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        ),
        "single-thread environment",
    )
    verify(0 < args.limit <= 40 and len(set(args.arms)) == len(args.arms), "inverse options")
    verify(len(set(args.noise)) == len(args.noise) and set(args.noise) <= {0.0, 1.0}, "noise")
    verify(not args.retry_failures or args.resume, "retry requires resume")
    if args.development:
        verify(
            args.group is None
            and args.panel is None
            and args.freeze is None
            and args.site
            and len(set(args.site)) == len(args.site),
            "development isolation",
        )
        ck = backend.provenance(args.fit, args.step)
        roster = dict(group="development", rows=[dict(site=s, status="admitted") for s in args.site])
    else:
        verify(args.group in ("validation", "test") and args.panel is not None and not args.site, "partition")
        verify(
            args.arms == list(inverse.HOLDOUTS) and args.noise == [0.0, 1.0] and args.limit == 40, "full group protocol"
        )
        training = data.roster(args.panel, "train")
        ck = assess.provenance(args.fit, args.step, training)
    record = dict(**identity(args), runtime=ident, scipy=scipy.__version__, environment={k: os.getenv(k) for k in ENV})
    key = assess.fingerprint(backend.name, ck, record["physics"], scripts(backend.sources))
    frozen = assess.guard(args.group, key, args.freeze)
    if not args.development:
        roster = data.roster(args.panel, args.group)
    tags = expected_tags(args.arms, args.noise)
    contract = dict(
        candidate=key,
        group=roster["group"],
        roster=roster,
        freeze=frozen,
        source=scripts(SOURCES),
        days=CALIBRATION_DAYS,
        check_days=CHECK_DAYS,
        limit=args.limit,
        arms=args.arms,
        noise=args.noise,
        seed=args.seed,
        root=str(args.root.resolve()),
        panel=str(args.panel.resolve()) if args.panel else None,
        fit_path=str(args.fit.resolve()),
        tags=tags,
    )
    if args.resume:
        record = json.loads((args.output / "run.json").read_bytes())
        verify(record["contract"] == contract, "resume contract changed")
        for site, entry in record["sites"].items():
            for tag, row in entry.get("results", {}).items():
                if row.get("status") == "ok":
                    package.checked(args.output / site / f"{tag}.npz", row["archive"])
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        record.update(
            contract=contract,
            sites={},
            channels=inverse.CHANNELS,
            obs=OBS,
            parameter_names=PARAMS,
            bounds=[inverse.LOWER.tolist(), inverse.UPPER.tolist()],
            prior=None,
            complete=False,
        )
    memory_watch(proc, args.output)
    predictor = backend(args.fit, ck)
    replay_cache = Executables()

    def save():
        record.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            summary=summary(roster, record["sites"], tags),
        )
        write(args.output / "run.json", record)

    save()
    for row in roster["rows"]:
        code = row["site"]
        if row["status"] != "admitted":
            record["sites"][code] = dict(status="physical_" + row["status"], reason=row["reason"])
            save()
            continue
        entry = record["sites"].setdefault(code, dict(status="pending", results={}))
        done = entry["results"]
        if all(tag in done and (done[tag]["status"] == "ok" or not args.retry_failures) for tag in tags):
            if any(done[tag]["status"] == "ok" for tag in tags):
                if args.development:
                    checked_case, _, _ = development_case(args.root, code, ident, record["physics"])
                else:
                    checked_case = data.load_case(args.panel, ident, record["physics"], row)
                for name in ("case", "initial", "weather"):
                    verify(entry[name] == checked_case.origin[name], "resume input changed")
            continue
        try:
            if args.development:
                case, folder, met = development_case(args.root, code, ident, record["physics"])
                reference = partial(development_reference, folder, case)
                entry["first_year"] = met["years"][0]["year"]
            else:
                case = data.load_case(args.panel, ident, record["physics"], row)
                reference = partial(panel_reference, args.panel, row, case)
                entry["first_year"] = 1963
            if any(v.get("status") == "ok" for v in done.values()):
                for name in ("case", "initial", "weather"):
                    verify(entry[name] == case.origin[name], "resume input changed")
            entry.update(
                case=case.origin["case"],
                initial=case.origin["initial"],
                weather=case.origin["weather"],
                baseline=case.params.tolist(),
            )
            training = interval(case.days, int(case.state.clock), 0, CALIBRATION_DAYS)
            predict, timing = predictor.prepare(case, training)
            entry["model_prepare"] = timing
            q0 = np.ones(4)
            (before, jac), entry["first_call"] = predict(q0)
            entry.update(initial_projection=np.asarray(before).tolist(), initial_jacobian=np.asarray(jac).tolist())
            args_p = jax.block_until_ready(jax.device_put((case.site, case.state, case.params, case.days)))
            replay, entry["replay_build"] = replay_cache.get("physical", inverse.physical, q0, *args_p)
            start_control, entry["initial_physical_cost"] = execute(replay, q0, *args_p)
            z, entry["base_reference"] = reference("base")
            base = z["obs"].copy()
            del z
            np.testing.assert_allclose(start_control, base, atol=1e-8, rtol=0)
            np.testing.assert_array_equal(np.asarray(start_control)[:, 0] == 0, base[:, 0] == 0)
            save()
        except Exception as exc:
            entry.update(status="site_failed", reason=f"{type(exc).__name__}: {exc}")
            for tag in tags:
                if tag not in done or (args.retry_failures and done[tag]["status"] != "ok"):
                    done[tag] = dict(status="failed", reason=entry["reason"])
            save()
            continue
        dest = args.output / code
        dest.mkdir(exist_ok=True)
        for arm in args.arms:
            for noise in args.noise:
                tag = f"{arm}-noise{noise:g}"
                if tag in done and (done[tag]["status"] == "ok" or not args.retry_failures):
                    continue
                try:
                    z, receipt = reference(arm)
                    truth = z["obs"].copy()
                    del z
                    expected = np.asarray(ARMS[arm])
                    clean = np.asarray(inverse.observe(truth[:CALIBRATION_DAYS]))
                    sigma = inverse.normalize(clean)
                    seed = args.seed + inverse.HOLDOUTS.index(arm)
                    observations = clean + np.random.default_rng(seed).normal(size=clean.shape) * sigma * noise
                    result = inverse.solve(predict, observations, sigma, q0, args.limit)
                    q = np.asarray(result["q"])
                    actual, replay_cost = execute(replay, q, *args_p)
                    actual = np.asarray(actual)
                    verify(np.isfinite(actual).all(), "invalid replay")
                    archive = dest / f"{tag}.npz"
                    digest = save_replay(archive, dict(obs=actual, clock=case.days.end_clock))
                    done[tag] = dict(
                        status="ok",
                        arm=arm,
                        noise=noise,
                        seed=seed,
                        reference=receipt,
                        expected=expected.tolist(),
                        diagnostics=result,
                        physical_parameters=(q * case.params).tolist(),
                        relative_error_percent=((q / expected - 1) * 100).tolist(),
                        observations=observations.tolist(),
                        sigma=sigma.tolist(),
                        replay_cost=replay_cost,
                        baseline_physical=inverse.physical_error(base, truth, clean, sigma, CALIBRATION_DAYS),
                        fitted_physical=inverse.physical_error(actual, truth, clean, sigma, CALIBRATION_DAYS),
                        fitted_physical_noisy_cost=inverse.physical_error(
                            actual, truth, observations, sigma, CALIBRATION_DAYS
                        )["objective"],
                        archive=digest,
                    )
                except Exception as exc:
                    done[tag] = dict(status="failed", arm=arm, noise=noise, reason=f"{type(exc).__name__}: {exc}")
                entry["status"] = "partial"
                save()
                print(code, tag, done[tag]["status"], flush=True)
        entry["status"] = "ok" if all(done.get(tag, {}).get("status") == "ok" for tag in tags) else "partial"
        save()
    verify(
        contract["source"] == scripts(SOURCES)
        and key["source"] == scripts(backend.sources)
        and key["protocol"] == assess.protocol(),
        "source changed",
    )
    record["complete"] = True
    save()
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group=roster["group"]))
    return record


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "fit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--group", choices=("validation", "test"))
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--site", nargs="+", choices=("109", "359"))
    parser.add_argument("--step", type=int)
    parser.add_argument("--arms", nargs="+", choices=inverse.HOLDOUTS, default=list(inverse.HOLDOUTS))
    parser.add_argument("--noise", type=float, nargs="+", choices=(0.0, 1.0), default=[0.0, 1.0])
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--cpu", type=int, default=18)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failures", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(options())
