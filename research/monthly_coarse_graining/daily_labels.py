"""Extract the physical inputs that directly reach photosynthesis and live carbon.

This is a training and audit tool, never a predictor. Each arm starts from
the fixed year-end state and evolves with the physical compact column only.
No future state or daily output may be fed to a free-running model.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from .compact_run import PARAMS, audit, compile_checked, execute, inputs, interval, read_case
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

# VCMAX25, MAINT_RESP_SLOPE_C, ALLOC_MIN, RESIDENCE_TIME multipliers.
# A mixed pair is kept separate to test interactions after training.
ARMS = {
    "base": (1.0,) * 4,
    "vc90": (0.9, 1.0, 1.0, 1.0),
    "vc110": (1.1, 1.0, 1.0, 1.0),
    "slow_minus": (1.0, 0.85, 0.90, 0.9),
    "slow_plus": (1.0, 1.15, 1.10, 1.1),
    "mixed_lo": (0.95, 1.1, 0.94, 1.08),
    "mixed_hi": (1.05, 0.9, 1.06, 0.92),
}


def simulate(site, initial, params, days):
    import jax
    import jax.numpy as jnp

    from .compact_model import advance

    def step(old, day):
        state, (daily, detail) = advance(site, old, params, day, trace=True)
        _, x, e, w, t, _, _, _ = detail

        def inlet(first, ends):
            return jnp.concatenate((first[None], ends[:-1]))

        # The annual firstcall changes root fractions and thermal diagnostics.
        # It leaves the previous humidity and root water supply untouched.
        labels = dict(
            humrel=inlet(old.fast.humrel, w.humrel),
            qsurf=inlet(old.fast.qsurf, e.qsurf),
            growth=w.growth,
            stempdiag=t.next_state.stempdiag[:, 0],
            shumdiag=w.shumdiag,
            gpp=x.gpp,
            gsmean=x.gsmean,
            active=x.assimilate,
            transpir=e.transpir,
            wet=e.wet,
            bare=e.bare,
            temp_sol=e.temp_sol,
            next_humrel=state.fast.humrel,
            next_qsurf=state.fast.qsurf,
            store=state.fast.soil.store,
            us=state.fast.soil.soil.us,
            lai=old.plant.lai,
            vcmax=old.plant.vcmax,
            veget=old.plant.veget,
            temp_growth=old.plant.temp_growth,
            carbon=state.plant.carbon,
        )
        return state, (daily, labels)

    return jax.lax.scan(step, initial, days)


def validate(fields, clock, start):
    n = len(clock)
    verify(all(len(v) == n and np.isfinite(v).all() for v in fields.values()), "nonfinite series")
    for k in ("qsurf", "humrel", "growth", "gpp", "active", "gsmean", "temp_sol"):
        verify(fields[k].shape == (n, 48), k)
    for k in ("stempdiag", "shumdiag"):
        verify(fields[k].shape == (n, 48, 11), k)
    np.testing.assert_array_equal(fields["clock"], clock)
    for k in ("humrel", "qsurf"):
        np.testing.assert_array_equal(fields[k][0, 0], getattr(start.fast, k))
        np.testing.assert_array_equal(fields[k][1:, 0], fields["next_" + k][:-1])
    np.testing.assert_array_equal(fields["gpp"][~fields["active"]], 0.0)
    np.testing.assert_allclose(fields["gpp"].sum(1), fields["obs"][:, 0], rtol=1.0e-13, atol=1.0e-13)
    verify(fields["carbon"].shape == (n, 21), "plant state")
    np.testing.assert_allclose(fields["carbon"][:, :12].sum(axis=1), fields["carbon.live_carbon"], rtol=1.0e-14)
    return dict(
        active=int(fields["active"].sum()),
        zero_days=int(np.sum(fields["obs"][:, 0] == 0)),
        range={k: [float(v.min()), float(v.max())] for k, v in fields.items() if v.dtype.kind == "f"},
    )


def compare_base(path, record, z):
    raw = (path / "run.json").read_bytes()
    old = json.loads(raw)
    verify(
        old["contract"]["case"] == record["origin"]["case"]
        and old["contract"]["mode"] == "control"
        and old["multipliers"] == [1.0] * 4,
        "control",
    )
    fields = package.read_npz(path / "daily.npz", old["daily"])
    n = len(z["clock"])
    peak = {}
    for k, v in fields.items():
        a, b = v[:n], z[k]
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, atol=1.0e-8, rtol=0.0, err_msg=k)
            peak[k] = float(np.max(abs(a - b)))
        else:
            np.testing.assert_array_equal(a, b, err_msg=k)
    np.testing.assert_array_equal(fields["obs"][:n, 0] == 0, z["obs"][:, 0] == 0)
    return dict(report=sha(raw), max_abs=peak)


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    verify(not args.learned and len(set(args.arms)) == len(args.arms), "unique physical arms")
    record = identity(args)
    data, met = read_case(args, ident, record)
    site, state, params, days, _, _ = data
    part = interval(days, int(state.clock), 0, args.days)
    args.output.mkdir(exist_ok=False, parents=True)
    record.update(format=1, days=len(part.end_clock), arms={}, parameter_axes=PARAMS, script=scripts(("daily_labels",)))
    values = jax.block_until_ready(jax.device_put((site, state, params, part)))
    exe, record["build"] = compile_checked(simulate, *values)
    for name in args.arms:
        actual = params * np.asarray(ARMS[name])
        (end, (d, labels)), timing = execute(exe, values[0], values[1], actual, values[3])
        end, d, labels = jax.device_get((end, d, labels))
        fields = package.flatten(d)
        metrics = audit(fields, state, end, 0, met["years"][0]["year"])
        verify(not (fields.keys() & labels.keys()), "key collision")
        fields.update(labels)
        checks = validate(fields, part.end_clock, state)
        if args.compare and name == "base":
            checks["readout_control"] = compare_base(args.compare, record, fields)
        digest = package.save_npz(args.output / (name + ".npz"), fields)
        record["arms"][name] = dict(
            sha=digest, multipliers=ARMS[name], parameters=actual.tolist(), timing=timing, **metrics, **checks
        )
        record.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, cpu_s=process_time() - c, wall_s=perf_counter() - t
        )
        write(args.output / "run.json", record)
        print(
            record["origin"]["bundle"]["site_code"], name, checks["zero_days"], timing, record["peak_mib"], flush=True
        )


if __name__ == "__main__":
    parser = inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=["base"])
    parser.add_argument("--compare", type=Path)
    run(parser.parse_args())
