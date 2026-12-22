"""B22: perturb only out-of-training-range neural CO2. Keep C3 and drivers intact."""

import argparse
import os
from functools import partial
from pathlib import Path
from time import perf_counter, process_time


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_root_long as ref
from . import window_long as long
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = ref.probe.BASE.parent / "co2"
PLAN = Path(__file__).with_name("BRIDGE_CO2_PROTOCOL.md")
PLAN_SHA = "7224c89a2364af4e8f958c4045f9748aa7e5e89e56d55d2a92ea712ef665353c"
SOURCES = tuple(dict.fromkeys((*ref.SOURCES, "signed_rooted", "bridge_co2")))
CONTROL = {
    43: "73a264f3866977c6919dc514e9b8b496506f64c35be542fb1221061ee7ebdf01",
    71: "70b5303ead3b7450422377c6d8bb61d6d7f783dded6da81047830791542862a8",
}
SLOPES = dict(full=1.0, hold=0.0, half=0.5)
LIMIT = 346.30
TRAIN = 24 * 365


def network_input(weather, slope):
    """Weather tensor for net.encode only. Preserve all other channels and the prefix exactly."""
    import jax.numpy as jnp

    if weather.ndim != 3 or weather.shape[1:] != (48, 13) or slope.shape != ():
        raise ValueError("B22 input shape")
    c = weather[..., -1]
    exposed = jnp.where((c <= LIMIT) | (slope == 1.0), c, LIMIT + slope * (c - LIMIT))
    return weather.at[..., -1].set(exposed)


def check_input(cc, norm):
    verify(cc.shape == (long.DAYS, 48) and np.isfinite(cc).all(), "B22 CO2 calendar")
    year = cc[::365, 0]
    np.testing.assert_array_equal(cc.reshape(48, -1), np.broadcast_to(year[:, None], (48, 365 * 48)))
    np.testing.assert_allclose(
        [year[:24].max(), year[-1], norm.weather.offset[-1], norm.weather.divisor[-1]],
        [LIMIT, 387.99, 320.38, 20.0],
        atol=1.0e-7,
        rtol=0,
    )
    verify(np.all(year[24:] > LIMIT), "B22 holdout range")
    return year.tolist()


def block(site, initial, params, days, p, norm, slope, *, signed):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import rooted_model as model
    from . import signed_rooted

    net = model.net
    w = net.atmosphere(days)
    new = network_input(w, slope)
    checkify.check(
        jnp.all(new[..., :-1] == w[..., :-1])
        & jnp.all(w[..., -1] == days.air.ccanopy)
        & jnp.all(jnp.isfinite(new))
        & jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1) < 1e-10),
        "B22 CO2 or root inputs",
    )
    # Physical air (including ccanopy) is the native array at every step.
    encoded = model.base.Atmosphere(days.air, net.encode(p, norm, new), days.new_year, days.end_clock)
    advance = signed_rooted.advance if signed else model.advance

    def step(old, day):
        state, daily = advance(site, old, params, day, p, norm)
        return state, (daily, state.roots)

    end, (daily, roots) = jax.lax.scan(step, initial, encoded)
    return end, (daily, roots, new[..., -1], encoded.air.ccanopy)


def verify_exposure(cc, exposed, physical, slope):
    np.testing.assert_array_equal(physical, cc)
    np.testing.assert_array_equal(exposed[:TRAIN], cc[:TRAIN])
    if slope == 1:
        np.testing.assert_array_equal(exposed, cc)
    else:
        np.testing.assert_allclose(exposed[TRAIN:], LIMIT + slope * (cc[TRAIN:] - LIMIT), atol=1e-10, rtol=0)


def simulate(compiler, case, p, norm, initial, mode, backend):
    import jax

    state = initial
    slope = np.float64(SLOPES[mode])
    chunks, times = [], []
    for i in range(0, long.DAYS, ref.BLOCK):
        days = long.interval(case.days, int(state.clock), i, ref.BLOCK)
        fn = partial(block, signed=backend == "signed")
        (state, values), timing = compiler.run(backend, fn, case.site, state, case.params, days, p, norm, slope)
        verify(int(state.clock) == int(days.end_clock[-1]), "B22 segmented clock")
        chunks.append(jax.device_get(values))
        times.append(timing)
    daily, roots, exposed, physical = jax.tree.map(lambda *xs: np.concatenate(xs), *chunks)
    end = jax.device_get(state)
    verify_exposure(np.asarray(case.days.air.ccanopy), exposed, physical, slope)
    fields = long.package.flatten(daily)
    fields["roots"] = roots
    final = long.package.flatten(dict(column=end))
    checks = long.daily_run.audit(fields, initial, end)
    verify(
        (roots >= 0).all()
        and np.max(abs(roots.sum(1) - 1)) < 1e-10
        and (backend != "strict" or (daily.obs[:, 0] >= 0).all()),
        "B22 roots and strict GPP",
    )
    np.testing.assert_array_equal(roots[-1], end.roots)
    np.testing.assert_array_equal(daily.clock, case.days.end_clock)
    return (
        fields,
        final,
        dict(
            status="ok",
            **checks,
            timing=times,
            network_co2=exposed[::365, 0].tolist(),
            negative_days=int(np.sum(daily.obs[:, 0] < 0)),
        ),
    )


def control(folder, old, backend, mode, fields, final):
    source = old["forecasts"][backend]["free"]
    verify(source["status"] == "ok" and source["control"]["pass_all"], "B21b unmodified forecast")
    left = long.package.read_npz(folder / backend / "free.npz", source["daily"])
    n = long.DAYS if mode == "full" else TRAIN
    x, gs = ref.compare_dict({k: v[:n] for k, v in left.items()}, {k: v[:n] for k, v in fields.items()})
    y = 0.0
    if mode == "full":
        y, _ = ref.compare_dict(long.package.read_npz(folder / backend / "free-end.npz", source["final"]), final)
    return dict(days=n, max_abs=max(x, y), gs_sum=gs, final_checked=mode == "full")


def run_site(compiler, site, case, truth, p, norm, old, source, path):
    import jax
    from jax.experimental.checkify import JaxRuntimeError

    from . import rooted_model

    verify(
        old["case"] == case.origin["case"] and old["params"] == case.params.tolist(),
        "B22 same physical case and parameters",
    )
    cc = check_input(np.asarray(case.days.air.ccanopy), norm)
    initial = jax.device_get(rooted_model.begin(p, case.state))
    path.mkdir(exist_ok=False)
    for backend in long.BACKENDS:
        (path / backend).mkdir()
    doc = dict(
        site=site,
        case=old["case"],
        params=old["params"],
        source_co2=cc,
        reference=old["reference"],
        forecasts={k: {} for k in long.BACKENDS},
        overlap={},
    )
    original = long.package.read_npz(source / "reference.npz", old["reference"])
    for k in ("obs", "clock", "roots", "carbon.valid"):
        np.testing.assert_array_equal(original[k], truth[k])
    for mode in SLOPES:
        outcomes = {}
        for backend in long.BACKENDS:
            cpu, wall = process_time(), perf_counter()
            try:
                fields, final, item = simulate(compiler, case, p, norm, initial, mode, backend)
            except JaxRuntimeError as exc:
                fields, final = None, None
                item = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
            else:
                item["control"] = control(source, old, backend, mode, fields, final)
                item["periods"] = long.periods(truth["obs"], fields["obs"])
            item.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)
            long.weak_directions.persist(path / backend, mode, fields, final, item)
            doc["forecasts"][backend][mode] = item
            outcomes[backend] = fields, final, item
        check = long.weak_directions.overlap(outcomes["strict"], outcomes["signed"])
        if check["status"] == "overlap":
            verify(check["passed"], "B22 strict/signed overlap")
        doc["overlap"][mode] = check
    return doc


def evidence(folder, record):
    verify(tuple(record["sites"]) == long.MAIN, "B22 site denominator")
    count, failed, max_abs, max_gs = 0, 0, 0.0, 0.0
    for site, data in record["sites"].items():
        for backend in long.BACKENDS:
            for mode in SLOPES:
                row = data["forecasts"][backend][mode]
                count += 1
                if row["status"] == "failed":
                    verify(row["reason"] and not {"daily", "final", "periods"} & row.keys(), "B22 failed attempt")
                    failed += 1
                    continue
                check = row["control"]
                verify(
                    row["status"] == "ok"
                    and check["days"] == (long.DAYS if mode == "full" else TRAIN)
                    and check["max_abs"] <= 1e-8
                    and check["final_checked"] == (mode == "full"),
                    "B22 control",
                )
                max_abs = max(max_abs, check["max_abs"])
                max_gs = max(max_gs, check["gs_sum"])
                part = folder / site / backend
                verify(
                    sha(part / (mode + ".npz")) == row["daily"] and sha(part / (mode + "-end.npz")) == row["final"],
                    "B22 forecast receipt",
                )
    verify(count == 48, "B22 seed attempts")
    return dict(total=count, ok=count - failed, failed=failed, max_abs=max_abs, gs_sum=max_gs)


def sealed(root, seed):
    folder = root / BASE / str(seed)
    digest = read_json(folder / "complete.json")["run"]
    r = read_json(folder / "run.json", digest)
    parent, stamp = ref.sealed(root, seed)
    verify(
        r["seed"] == seed
        and r["protocol"] == sha(PLAN) == PLAN_SHA
        and r["source"] == scripts(SOURCES)
        and r["physics"] == long.long_panel.PHYSICS
        and r["precision"] == "float64"
        and r["backend"] == "cpu"
        and r["parent"] == ref.ORIGINAL[seed]
        and r["control"] == stamp == CONTROL[seed]
        and r["runtime"] == parent["runtime"]
        and r["checkpoint"] == parent["checkpoint"]
        and r["slopes"] == SLOPES
        and r["limit"] == LIMIT
        and r["summary"] == evidence(folder, r)
        and not (folder / "failure.json").exists(),
        "B22 forecast binding",
    )
    return r, digest


def run(args):
    tic, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    ref.probe.trace.batch_parents.check_runtime(args, ids)
    root, seed, path = args.root, args.seed, args.output
    verify(
        root.resolve() == ref.assess.ROOT.resolve()
        and path.resolve() == (root / BASE / str(seed)).resolve()
        and sha(PLAN) == PLAN_SHA
        and not path.exists(),
        "B22 scope",
    )
    orig, old, refs, _, _, _, p, norm = ref.inputs(root, seed, ident)
    parent, stamp = ref.sealed(root, seed)
    verify(stamp == CONTROL[seed] and parent["runtime"] == ident, "B22 unchanged B21b record")
    control_path = root / ref.BASE / str(seed)
    r = dict(
        **ids,
        runtime=ident,
        seed=seed,
        protocol=PLAN_SHA,
        source=scripts(SOURCES),
        slopes=SLOPES,
        limit=LIMIT,
        control=stamp,
        parent=ref.ORIGINAL[seed],
        checkpoint=parent["checkpoint"],
        sites={},
        builds={},
    )
    compiler = long.signed_audit.Compiler(r["builds"])
    path.mkdir(parents=True, exist_ok=False)

    def save():
        mem = proc.memory_info()
        r.update(
            cpu_s=process_time() - tic,
            wall_s=perf_counter() - wall,
            peak_mib=mem.peak_wset / 2**20,
            private_mib=mem.peak_pagefile / 2**20,
        )
        write(path / "run.json", r)

    try:
        for site in long.MAIN:
            case, truth = ref.physical_input(root, site, ident, refs, old["sites"][site], orig / site)
            r["sites"][site] = run_site(
                compiler, site, case, truth, p, norm, parent["sites"][site], control_path / site, path / site
            )
            del case, truth
            save()
            print(seed, site, round(r["cpu_s"], 2), round(r["private_mib"], 2), flush=True)
        r["summary"] = evidence(path, r)
        verify(
            sha(orig / "run.json") == ref.ORIGINAL[seed]
            and sha(control_path / "run.json") == stamp
            and scripts(SOURCES) == r["source"]
            and sha(PLAN) == PLAN_SHA
            and proc.cpu_affinity() == [args.cpu],
            "B22 unchanged inputs",
        )
        save()
        write(path / "complete.json", dict(run=sha(path / "run.json")))
        print("complete", r["summary"], flush=True)
    except Exception as exc:
        write(
            path / "failure.json",
            dict(
                site=site,
                reason=repr(exc),
                source=r["source"],
                cpu_s=process_time() - tic,
                wall_s=perf_counter() - wall,
            ),
        )
        raise


if __name__ == "__main__":
    run(cli)
