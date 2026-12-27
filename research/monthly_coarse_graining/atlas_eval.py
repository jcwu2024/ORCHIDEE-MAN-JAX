"""D9 free rollout for the 68 development sites. This process never reads targets."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import atlas_data as data
from . import atlas_fit as fit
from . import atlas_plan as plan
from . import atlas_publish as publish
from . import joint_common as jc
from . import joint_eval as ev
from . import joint_fit as old
from . import large_eval, large_eval_report
from . import large_eval_core as core
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import teacher50_store as store
from .bridge_origin_data import Case
from .delivery_capture import sha, verify

D7C = "0043e0a31b528b079b923674039fcc38d3191889bce62e329fb3a8e8ffd00704"
SOURCES = tuple(dict.fromkeys((*fit.SOURCES, *ev.SOURCES, *publish.SOURCES, "atlas_eval")))


def name(epoch):
    if epoch == -1:
        return "D4"
    if epoch == 0:
        return "D7C"
    verify(1 <= epoch <= 999, "bad epoch")
    return f"D9-{epoch:03}"


def endpoint(root, epoch, attempt, pin):
    model = name(epoch)
    if epoch <= 0:
        verify(pin is None and attempt == 1, "frozen endpoint")
        runner, release, seen = ev.model(root, "M96" if epoch == -1 else "C")
        if seen:
            plan.fit_only(list(seen))
        if epoch == 0:
            verify(release["release"] == D7C, "D7 checkpoint")
        return runner, dict(name=model, release=release)
    verify(pin is not None, "D9 parent required")
    _, norm = old.frozen(root)
    p, last, _, row, seal = fit.load(root, epoch, attempt, pin, norm)
    verify(
        row["source"] == common.scripts(fit.SOURCES) and row["binding"]["normalization"] == jc.fingerprint(norm),
        "D9 weights",
    )
    return core.Runner(p, norm), dict(
        name=model, release=seal, epoch=epoch, attempt=attempt, network=last["network"], updates=row["total_updates"]
    )


def case(root, s, ident, records):
    verify(s in plan.DEV, "development data only")
    path = root / data.OUT / "sites" / s / "input-01"
    r, pin = common.verified(path, s, "input")
    publish.input_version(r)
    data.original(root, s, r, ident, records)
    start, days, _, _ = inputs.load(path, s, digest=pin)
    x = Case(**start, days=days)
    np.testing.assert_array_equal(x.params, r["paper"]["parameter_readback"])
    verify(
        core._admit(x) == jc.DAYS and int(np.asarray(x.site.heat.njsc).item()) == plan.SITES[s],
        "complete forecast origin",
    )
    return x, pin


def release(root, model, s, run=1):
    verify(s in plan.DEV and 1 <= run <= 99, "development partition")
    return root / data.OUT / "eval" / f"{model}-{run:02}" / s


def forecast(a, runner, model, ident, s, records):
    path = release(a.root, model["name"], s, a.run)
    if (path / "complete.json").is_file():
        record, token = store.sealed(path)
        verify(
            record["model"] == model
            and record["site"] == s
            and record["source"] == common.scripts(SOURCES)
            and record["runtime"] == ident
            and record["protocol"] == plan.PROTOCOL,
            "wrong completed run",
        )
        return token
    start = perf_counter(), process_time()
    old.capacity(a.root, 2 * 2**30)
    folder = a.root / data.OUT / "sites" / s / "input-01"
    record = dict(
        site=s,
        model=model,
        protocol=plan.PROTOCOL,
        split=plan.SPLIT_SHA,
        physics=plan.meta.TREE,
        source=common.scripts(SOURCES),
        runtime=ident,
        njsc=plan.SITES[s],
        columns=list(ev.COLUMNS),
        modes={},
    )
    if not (folder / "complete.json").exists():
        raw = (folder / "failure.json").read_bytes()
        fail = json.loads(raw)
        verify(fail["site"] == s and fail["plan"] == plan.PROTOCOL and fail["stage"] == "input", "weather status")
        path.mkdir(parents=True, exist_ok=False)
        record.update(no_weather=sha(raw), reason=fail["reason"])
    else:
        x, pin = case(a.root, s, ident, records)
        record.update(inputs=pin, params=np.asarray(x.params).tolist())
        path.mkdir(parents=True, exist_ok=False)
        for mode in ("strict", "signed"):
            signed = mode == "signed"
            call, obs, fields = runner.forecast(x, signed=signed)
            out = record["modes"][mode] = dict(call=call)
            verify(call.get("parameters") == record["params"] and call.get("initial_clock") == 0, "origin")
            ok = large_eval.admissible(call, obs, fields, signed, jc.DAYS)
            print(model["name"], s, mode, call["status"], call["call"], flush=True)
            if ok:
                large_eval_report.observations(obs, call)
                out["digest"] = store.saved(path / (mode + ".npz"), dict(obs=obs, annual=core.annual(obs)))
            del fields, obs
    record.update(**store.elapsed(start))
    return store.seal(path, record)


def main(a):
    data.active(a.root)
    proc, ident = common.runtime(a)
    verify(
        ident["source_sha256"] == store.PACKAGE and len(a.site) == len(set(a.site)) and set(a.site) <= set(plan.DEV),
        "bounded rollout",
    )
    checks, _ = inputs.checked_files(a.root)
    for epoch in a.epoch:
        runner, info = endpoint(a.root, epoch, a.attempt if epoch > 0 else 1, a.pin if epoch > 0 else None)
        print("loaded", info, flush=True)
        for s in a.site:
            pin = forecast(a, runner, info, ident, s, checks)
            print("released", s, pin, proc.memory_info().peak_wset / 2**20, flush=True)
        del runner


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--cpu", required=True, type=int)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--epoch", type=int, nargs="+", required=True)
    p.add_argument("--pin")
    p.add_argument("--site", choices=plan.DEV, nargs="+", required=True)
    main(p.parse_args())
