"""Test rain extrapolation, boundary information and the short-window tangent separately."""

import argparse
import json
import sys
import time
from pathlib import Path

from .paired_cost import pin


def run(args):
    proc = pin(args.cpu)
    import jax
    import jax.numpy as jnp
    import numpy as np

    from .audit_v6 import EDGES, write_csv
    from .canopy_cost import capture, prepare
    from .causal_audit import pack
    from .causal_data import from_v6, packet
    from .causal_water import column, make_month, support
    from .delivery_capture import sha, verify
    from .memory_swap import weights

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "runtime")
    raw = (args.transfer / "run.json").read_bytes()
    cal = json.loads(raw)
    coeff = tuple(map(np.array, cal["coefficients"]))
    prior = np.genfromtxt(args.transfer / "days.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
    x, dz, zz, _, p, climate, _, _, initial = from_v6(args, 1, 1962)
    verify(initial == cal["inputs"][0], "same fitting window")
    frames, _, _, _, source = capture(args.root)
    verify(source == cal["template"], "C3 template")
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    w = weights(dz)
    advance = make_month(column(dz, zz), template, w)
    month = jax.jit(advance)
    maximum = x[1:59, :, 6].max()
    results = []
    windows = ((1, 1962), (1, 1963), (1, 1964), (1, 1990), (2, 1963), (2, 1964))
    if args.panel:
        windows = [(i, y) for i in (1, 2) for y in range(1967, 2003, 5)]
    sources = []
    for i, y in windows:
        met, dy, zy, s, par, gas, d, mc, entry = from_v6(args, i, y)
        verify((entry in cal["inputs"]) != args.panel, entry)
        sources.append(entry)
        np.testing.assert_array_equal(dy, dz)
        np.testing.assert_array_equal(zy, zz)
        observed = (d["nroot"][2:] > 0) @ (2 ** np.arange(11))
        before = prior[prior["label"] == f"v6_{i}_{y}"]

        def assess(mode, gpp, water, mask):
            true = d["GPP"][1:]
            diff = gpp - true
            edges = np.maximum(EDGES[:-1] - 1, 0)
            changes = np.flatnonzero(mask != observed)
            return dict(
                site=entry["site"],
                year=y,
                mode=mode,
                gpp=gpp.sum(),
                target=true.sum(),
                monthly_pct=100 * abs(np.add.reduceat(diff, edges)).sum() / true.sum(),
                day_abs=abs(diff).sum(),
                mask_days=len(changes),
                first=int(changes[0] + 2) if len(changes) else None,
                zero_days=((gpp == 0) != (true == 0)).sum(),
                rain_extra=np.maximum(met[1:, :, 6] - maximum, 0).sum(),
                water_mae=abs((water - mc[2:] @ w)[EDGES[1:] - 2]).mean(),
            )

        if args.panel:
            variants = ["free", "rain"]
        else:
            results.append(assess("free", before["gpp"], before["water"], before["mask"]))
            variants = ["rain", "both", "water", "roots"] if i == 1 else ["rain"]
        for mode in variants:
            current = s
            sequence = []
            for m, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:], strict=True)):
                a = max(a, 1)
                if m and mode in ("both", "water", "roots"):
                    water = mc[a] if mode in ("both", "water") else current.soil.mc
                    roots = d["nroot"][a] if mode in ("both", "roots") else current.soil.roots
                    soil, _ = support(jnp.array(water), jnp.array(roots), dz, False)
                    current = current._replace(soil=jax.device_get(soil))
                flags = np.array([0.0, 0.0, maximum if mode == "rain" else np.inf])
                current, o = jax.device_get(month(current, par, gas, coeff, pack(met[a:b]), int(b - a), flags))
                verify(np.isfinite(o["frames"]).all() and abs(o["residual"]).max() < 1e-8, "trajectory")
                mask = (o["roots"] > 0) @ (2 ** np.arange(11))
                verify(abs(o["frames"][:, :, 7]).max() < 1e-8, "water balance")
                sequence.append(
                    np.column_stack((o["frames"][:, :, 0].sum(1), o["mc"] @ w, mask, o["npp"], o["mass"]))[: b - a]
                )
            values = np.concatenate(sequence)
            result = assess(mode, *values[:, :3].T)
            if args.panel:
                diff = values[:, 3] - d["NPP"][1:]
                result.update(
                    npp=values[:, 3].sum(),
                    true_npp=d["NPP"][1:].sum(),
                    monthly_npp_abs=abs(np.add.reduceat(diff, np.maximum(EDGES[:-1] - 1, 0))).sum(),
                    agb_error=values[-1, 4] - d["AGB"][-1],
                    bgb_error=values[-1, 5] - d["BGB"][-1],
                )
            results.append(result)
        print(i, y, round(time.process_time(), 2), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "cases.csv", results)
    if args.panel:
        report = dict(
            command=sys.argv,
            transfer=sha(raw),
            source=sha(Path(__file__).read_bytes()),
            rain_max=maximum,
            cpu_s=time.process_time(),
            peak_mib=proc.memory_info().peak_wset / 2**20,
            inputs=sources,
            python=sys.executable,
            jax=jax.__version__,
        )
        (args.output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        return

    def measure(ratio, s, param, gas, co, inp):
        # Perturb during the first daily vegetation update from a shared day-one state.
        active = param.at[3].multiply(ratio)

        def step(state, item):
            weather, length = item
            new, out = advance(state, active, gas, co, weather, length, jnp.array([0.0, 0.0, jnp.inf]))
            return new, jnp.array([out["frames"][:, :, 0].sum(), out["npp"].sum(), new.soil.mc @ w])

        return jax.lax.scan(step, s, (inp, jnp.array([30, 28, 31])))[1]

    state = packet(args, 100, 1)
    inputs = (state, p, climate, coeff, np.stack([pack(x[a:b]) for a, b in [(1, 31), (31, 59), (59, 90)]]))
    direct = jax.jit(measure)
    tangent = jax.jit(lambda r, *a: jax.jvp(lambda v: measure(v, *a), (r,), (1.0,)))
    base = np.array(direct(1.0, *inputs))
    for label, fn in (("direct", direct), ("jvp", tangent)):
        jax.block_until_ready(fn(1.0, *inputs))
        start = time.process_time()
        t = time.perf_counter()
        for _ in range(3):
            val = jax.device_get(fn(1.0, *inputs))
        print(label, time.process_time() - start, flush=True)
        cal[label + "_s"] = (time.perf_counter() - t) / 3
        cal[label + "_cpu_s"] = (time.process_time() - start) / 3
    primal, deriv = val
    print("JVP", deriv, flush=True)
    rows = []
    for h in (1e-6, 1e-4, 1e-2, 0.1):
        a, b = [np.array(direct(1 + r, *inputs)) for r in (h, -h)]
        for i, m in enumerate(("Jan", "Feb", "Mar")):
            for j, k in enumerate(("GPP", "NPP", "storage")):
                rows.append(
                    dict(
                        h=h,
                        month=m,
                        field=k,
                        base=base[i, j],
                        primal=primal[i, j],
                        ad=deriv[i, j],
                        fd=(a[i, j] - b[i, j]) / (2 * h),
                        plus=a[i, j],
                        minus=b[i, j],
                    )
                )
    write_csv(args.output / "sensitivity.csv", rows)
    report = dict(
        command=sys.argv,
        transfer=sha(raw),
        source=sha(Path(__file__).read_bytes()),
        rain_max=maximum,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        timings={k: v for k, v in cal.items() if k.startswith(("direct_", "jvp_"))},
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "delivery", "inputs", "transfer", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    cli.add_argument("--panel", action="store_true")
    run(cli.parse_args())
