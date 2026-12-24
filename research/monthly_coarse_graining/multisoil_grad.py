"""PFT14 scale derivatives through 1961 cold establishment and the next annual switch."""

import argparse
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .compact_run import OBS, PARAMS, execute, interval
from .compact_sensitivity import SCORES, events, features
from .delivery_capture import verify
from .multisoil_common import SITES, job, station
from .multisoil_input import SOURCES as INPUT_SOURCES
from .multisoil_input import load

SOURCES = (*INPUT_SOURCES, "multisoil_grad", "bridge_cold_model", "compact_model", "compact_sensitivity", "compact_run")


def forward(q, start, first, tail):
    import jax.numpy as jnp

    from .bridge_cold_model import physical_first
    from .compact_model import integrate

    params = start["params"] * q
    site = start["site"]
    state, day, _ = physical_first(site, start["column"], params, start["seed"], first)
    final, daily = integrate(site, state, params, tail)
    flags = jnp.column_stack(
        (
            daily.obs[:, 0] == 0,
            daily.ledger.water_available,
            daily.roots > 0,
            daily.carbon.limit_w < daily.carbon.limit_n,
        )
    )
    return jnp.vstack((day.obs, daily.obs)), (flags, final.clock)


def tangent(v, start, first, tail):
    import jax
    import jax.numpy as jnp

    def run(q):
        return forward(q, start, first, tail)

    return jax.jvp(run, (jnp.ones_like(v),), (v,), has_aux=True)


@cache
def checked(fn):
    import jax
    from jax.experimental import checkify

    return jax.jit(checkify.checkify(fn))


def checkpoints(daily, stops):
    """Summarise each prefix using the established mean flux and terminal stock convention."""
    import jax.numpy as jnp

    return np.stack([np.asarray(features(jnp.asarray(daily[:n]))) for n in stops])


def compare(x, y, *, atol, rtol):
    x, y = np.asarray(x), np.asarray(y)
    verify(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "invalid comparison")
    delta = np.abs(x - y)
    scaled = delta / (atol + rtol * np.maximum(abs(x), abs(y)))
    worst = np.unravel_index(scaled.argmax(), scaled.shape)
    return dict(
        atol=atol,
        rtol=rtol,
        max_abs=float(delta.max()),
        max_scaled=float(scaled.max()),
        misses=int(np.sum(scaled > 1)),
        worst=list(map(int, worst)),
        at_worst=[float(x[worst]), float(y[worst])],
        ok=bool(scaled.max() <= 1),
    )


def run_case(start, days, *, count=367):
    import jax

    verify(int(start["column"].clock) == 0 and start["params"].shape == (4,) and count >= 2, "cold inputs")
    part = interval(days, 0, 0, count)
    first = jax.tree.map(lambda x: x[0], part)
    tail = interval(part, 48, 1, count - 1)
    args = jax.device_put((start, first, tail))
    stops = sorted({n for n in (7, 28, 365, count) if n <= count})
    calls = []

    def invoke(fn, label, v):
        out, timing = execute(checked(fn), v, *args)
        calls.append(dict(call=label, **timing))
        obs, (flags, clock) = out[0], out[-1]
        verify(int(clock) == count * 48 and np.isfinite(obs).all(), label)
        return tuple(map(np.asarray, (obs, flags, *out[1:-1])))

    base, flags = invoke(forward, "base", np.ones(4))
    derivatives, probes = [], []
    for axis, v in zip(PARAMS, np.eye(4), strict=True):
        primal, mask, grad = invoke(tangent, axis, v)
        np.testing.assert_allclose(primal, base, atol=2e-9, rtol=1e-10)
        np.testing.assert_array_equal(mask, flags)
        verify(np.isfinite(grad).all(), axis)
        derivatives.append(checkpoints(grad, stops))
    jvp = np.stack(derivatives)
    for h in (1e-5, 1e-6):
        fd, changes = [], {}
        for axis, v in zip(PARAMS, np.eye(4), strict=True):
            pair = [invoke(forward, f"{axis} {s * h:g}", 1 + s * h * v) for s in (-1, 1)]
            fd.append(checkpoints((pair[1][0] - pair[0][0]) / (2 * h), stops))
            changes[axis] = [events(flags, z[1]) for z in pair]
        gap = compare(jvp, fd, atol=1e-6, rtol=1e-4)
        probes.append(dict(step=h, difference=np.asarray(fd).tolist(), events_from_day2=changes, gap=gap))
        if gap["ok"]:
            break
    return dict(
        parameters=PARAMS,
        values=start["params"].tolist(),
        outputs=OBS,
        metrics=SCORES,
        prefix_days=stops,
        start_clock=0,
        final_clock=48 * count,
        base=checkpoints(base, stops).tolist(),
        jvp=jvp.tolist(),
        probes=probes,
        passed=probes[-1]["gap"]["ok"],
        calls=calls,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tag", type=int, required=True)
    parser.add_argument("--sites", choices=SITES, nargs="+", required=True)
    parser.add_argument("--cpu", type=int, default=20)
    args = parser.parse_args()
    for site in args.sites:
        folder = station(args.root, site)
        case = SimpleNamespace(**vars(args), site=site, output=folder / f"gradient-{args.tag:02d}")
        job(case, "gradient", SOURCES, probe_site)


def probe_site(args, record):
    folder = args.output.parent / "input-01"
    start, days, _, digest = load(folder, args.site, last=1965)
    np.testing.assert_array_equal(start["site"].heat.njsc, SITES[args.site])
    record.update(input_report=digest)
    result = run_case(start, days)
    record.update(result)
    print(args.site, result["probes"][-1]["gap"], flush=True)


if __name__ == "__main__":
    main()
