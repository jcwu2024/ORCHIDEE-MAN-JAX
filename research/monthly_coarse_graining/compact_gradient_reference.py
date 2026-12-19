"""Cross-check the 359/1963 column against the frozen production CPU JVPs.

The reference differentiates by one physical parameter unit, unlike the
dimensionless multiplier coordinates of compact_sensitivity. Both biomass
outputs here are means over the 365 daily stocks, not last-day stocks.
"""

import argparse
import json
from time import perf_counter, process_time

import numpy as np

from .compact_run import PARAMS, compile_checked, execute, inputs, interval, read_case
from .delivery_capture import HANDOFF, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .hybrid_inputs import checked
from .memory_inputs import runtime

DIGESTS = {
    "design.json": "d7d6c01d83ee8f5d451db2a52524fe6003d3051ff1ddfa6a17e193983d07976a",
    "run/annual-jvp.json": "ae10d02352ee9f236f63c84ad8887caefb04a24008e3dabbcb38d611806f8664",
    "run/ordinary.json": "23a70875828f5ad59f3012cd4b66bd7663110e873f4cd0a05c2bf02a305c5784",
    "run/used_run.def": "bb3315bffc8308e7aaf44cf94f354589990a2901a67abb8e8d532e2b2805c254",
}
METRICS = ("GPP", "NPP", "AGB", "BGB", "MAINT_RESP", "GROWTH_RESP")


def compare_decks(a, b):
    changes = []
    for x, y in zip(a.decode().splitlines(), b.decode().splitlines(), strict=True):
        if x == y:
            continue
        key, v = x.split("=", 1)
        key2, v2 = y.split("=", 1)
        verify(key == key2 and key.strip() in {k + "__00014" for k in PARAMS} and float(v) == float(v2), key)
        changes.append(key.strip())
    return changes


def reference(root, case, origin):
    base = root / HANDOFF / "annual/ad"
    archive = {k: checked(base / k, v) for k, v in DIGESTS.items()}
    design = json.loads(archive["design.json"])
    plain = json.loads(archive["run/ordinary.json"])
    ad = json.loads(archive["run/annual-jvp.json"])
    verify(
        ad["ordinary_sha256"] == DIGESTS["run/ordinary.json"]
        and plain["annual_design_sha256"] == DIGESTS["design.json"],
        "link",
    )
    m = origin["bundle"]
    initial = m["start"]
    verify(m["package"] == design["python_source_sha256"] == plain["runtime"]["source_sha256"], "code")
    verify(design["site"] == initial["site"] and design["year"] == initial["year"], "site/year")
    verify(
        design["predecessor_sha256"] == initial["checkpoint_sha256"]
        and design["forcing_sha256"] == initial["forcing_sha256"],
        "origin",
    )
    verify(
        {initial["checkpoint_sha256"], initial["forcing_sha256"], m["config"], DIGESTS["run/used_run.def"]}
        == set(plain["input_sha256"].values()),
        "inputs",
    )
    differences = compare_decks(checked(case / "used_run.def", m["deck"]), archive["run/used_run.def"])
    names = [k.lower() for k in PARAMS]
    np.testing.assert_array_equal([plain["parameters"][k] for k in names], initial["parameter_readback"])
    verify(tuple(plain["metrics"][:6]) == METRICS, "reference labels")
    primal = np.asarray(plain["ordinary_daily"])[:, :6]
    derivatives = np.asarray([[ad["directions"][k]["annual_mean_direction"][m] for m in METRICS] for k in names])
    verify(primal.shape == (365, 6) and derivatives.shape == (4, 6), "reference shape")
    return primal, derivatives, differences


def evaluate(params, site, state, days, p, norm):
    import jax
    import jax.numpy as jnp

    from .compact_model import integrate

    def daily(z):
        return integrate(site, state, z, days, p, norm)[1].obs

    def one(v):
        x, dx = jax.jvp(daily, (params,), (v,))
        return x, dx.mean(axis=0)

    return jax.vmap(one, out_axes=(None, 0))(jnp.eye(4))


def comparison(y, g, ref, refg):
    verify(np.isfinite(y).all() and np.isfinite(g).all(), "outputs")
    gap = np.abs(g - refg)
    return dict(
        daily_max_abs=np.max(np.abs(y - ref), axis=0).tolist(),
        mean_bias=np.mean(y - ref, axis=0).tolist(),
        derivative=g.tolist(),
        native_derivative=refg.tolist(),
        absolute_gap=gap.tolist(),
        changed_sign=np.argwhere(np.sign(g) != np.sign(refg)).tolist(),
        max_abs=float(gap.max()),
        daily_pass=bool(np.max(abs(y - ref)) <= 2.0e-9),
        close=bool(np.allclose(g, refg, atol=1.0e-9, rtol=1.0e-8)),
    )


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    record = identity(args)
    data, met = read_case(args, ident, record)
    site, state, params, days, p, norm = data
    verify(args.days in (None, 365) and met["years"][0]["co2"] == 318.57, "1963")
    segment = interval(days, int(state.clock), 0, 365)
    verify(int(segment.end_clock[-1]) == 52560, "clock")
    values = jax.block_until_ready(jax.device_put((params, site, state, segment, p, norm)))
    args.output.mkdir(exist_ok=False, parents=True)
    exe, built = compile_checked(evaluate, *values)
    (y, g), timing = execute(exe, *values)
    ref, refg, changes = reference(args.root, args.case, record["origin"])
    summary = comparison(np.asarray(y), np.asarray(g), ref, refg)
    record.update(
        archive=DIGESTS,
        parameters=PARAMS,
        metrics=METRICS,
        deck_text=changes,
        comparison=summary,
        reference_script=scripts(("compact_gradient_reference",)),
        build=built,
        timing=timing,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    print(summary["daily_max_abs"], summary["max_abs"], summary["changed_sign"], timing, flush=True)
    if not args.learned:
        verify(summary["daily_pass"] and summary["close"], "control differs from archived production JVP")


if __name__ == "__main__":
    run(inputs(argparse.ArgumentParser(description=__doc__)).parse_args())
