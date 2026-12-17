"""Replay half-hour partitions and test the VCMAX25 gradient independently."""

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

    from jax_orchidee.sechiba import enerbil as en

    from .audit_v6 import write_csv
    from .canopy_cost import capture, prepare
    from .causal_compare import read, vector
    from .causal_data import from_v6, packet
    from .causal_water import Soil, column
    from .delivery_capture import sha, verify
    from .delivery_feedback import load_pair
    from .exchange import Air, advance_month, bare_limit, correction, fractions, interception, wind_at_2m
    from .memory_swap import D, load_packet, weights

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "cpu")
    start = time.perf_counter()
    audit = (args.trial / "run.json").read_bytes()
    previous = json.loads(audit)
    frames, _, _, _, source = capture(args.root)
    verify(source == previous["template"], "template")
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    controls = []
    for i, site, year in [(2, "359", 1963), (1, "109", 1962)]:
        x, dz, zz, _, p, gas, _, _, init = from_v6(args, i, year)
        step = column(dz, zz, with_tile=True)
        w = weights(dz)
        f, _, rec = load_pair(args.delivery / "control", args.observed, site, 100)
        n = len(f["lai"])

        def a(k):
            return f[k].ravel()[48:]

        met = x[1:n].reshape(-1, 9).copy()
        raw_wind = met[:, 5].copy()
        for j, k in [(0, "t2m"), (1, "pb"), (2, "qair"), (3, "swdown"), (6, "rain"), (8, "temp_growth")]:
            np.testing.assert_allclose(met[:, j], a(k), atol=1e-8, rtol=0)
        met[:, 5] = a("wspeed")
        np.testing.assert_allclose(met[:, 1] * 100 / (287.05 * met[:, 0]), a("rho"), atol=1e-9, rtol=0)
        prev = en.qsat_moisture_qsatcalc(a("surface_temp"), a("pb"))
        air = Air(*map(a, ("store_in", "resistance", "limit", "qsurf")))

        def partition(env, h, lai, vc, air, drag, rho, sat):
            return fractions(template, env, h, lai, vc, gas, air, drag, rho, sat)

        g, tr, wet, bare, res, cap = jax.device_get(
            jax.jit(jax.vmap(partition))(met, a("humrel"), a("lai"), a("vcmax"), air, a("drag"), a("rho"), prev)
        )
        speed_drag = met[:, 5] * a("drag")
        demand = 1800 * a("rho") * speed_drag * (a("qsat_new") - a("qair"))
        store, ground = interception(air.store, cap, a("lai"), a("rain"), wet * demand)

        def one(s, net, t, ev, cor, gap):
            after, _, tile, k, tab = step(s, net, t)
            return after.mc, bare_limit(tile, k, tab, dz, w, ev, cor, gap)

        s = Soil(*(f[k].reshape(-1, 11)[47:-1] for k in ("liquid", "roots", "uptake")))
        cor = jax.vmap(correction)(a("t2m"), a("pb"), a("rho"), speed_drag, wet + tr + bare, a("potential"))
        mc, limit = jax.device_get(
            jax.jit(jax.vmap(one))(s, a("ground") - a("bare"), a("transpir"), a("potential"), cor, 1 - a("veget"))
        )

        def error(u, v):
            return float(np.max(abs(np.asarray(u) - v)))

        checks = {
            k: error(y, a(k))
            for k, y in (
                ("gpp", g),
                ("transpir", tr * demand),
                ("wet", wet * demand),
                ("bare", bare * demand),
                ("store", store),
                ("ground", ground),
                ("capacity", cap),
            )
        }
        checks.update(
            resistance=error(res[:-1], a("resistance")[1:]),
            mc=error(mc, f["liquid"].reshape(-1, 11)[48:]),
            limit=error(limit, a("limit_out")),
        )
        controls.append(
            dict(
                site=site,
                n=len(g),
                closure=checks,
                min_store=float(a("store").min()),
                ratio=np.quantile(met[:, 5] / raw_wind, [0, 0.5, 1]).tolist(),
                digest=rec["recorded"]["frames_sha256"],
            )
        )
        print(site, checks, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "control.json").write_text(json.dumps(controls, indent=2), encoding="utf8")
    verify(init == previous["init"] and previous["observed"] == controls[-1]["digest"], "calibration")
    h = load_packet(args, json.loads((args.inputs / "run.json").read_bytes()), 100, 1).fields_by_component[D]

    def value(k):
        return float(np.asarray(h[k]).ravel()[-1])

    state = packet(args, 100, 1)
    initial = (
        state,
        Air(value("qsintveg"), value("rstruct"), value("evap_bare_lim"), state.humidity),
        float(en.qsat_moisture_qsatcalc(np.array([value("temp_sol")]), np.array([x[1, 0, 1]]))[0]),
    )
    x[:, :, 5] = wind_at_2m(x[:, :, 5], value("z0m"))
    buf = np.zeros((3, 31, 48, 14))
    for j, (a, b) in enumerate(((1, 31), (31, 59), (59, 90))):
        buf[j, : b - a, :, :9] = x[a:b]
    advance = advance_month(step, template, dz, w)

    def march(delta, s, param, gas, coeff, met):
        active = param.at[3].multiply(1 + delta)

        def next_month(s, inp):
            y, days = advance(s, active, gas, coeff, inp[0], inp[1], jnp.zeros(6))
            return y, days[:, jnp.array([0, 5])].sum(0)

        return jax.lax.scan(next_month, s, (met, jnp.array([30, 28, 31])))[1][-1]

    direct = jax.jit(march)
    tangent = jax.jit(lambda *args: jax.jvp(lambda v: march(v, *args), (0.0,), (1.0,)))
    trials = read(args.trial / "months.csv")
    ref = json.loads((args.transfer / "run.json").read_bytes())

    def observed(d):
        path = args.transfer / f"arm_{d}.csv"
        verify(sha(path.read_bytes()) == ref["arms"][path.name], "teacher")
        return vector(read(path))[2]

    rows = []
    for name, cal in [("free", "59"), ("long", "95")]:
        coeff = tuple(map(np.array, previous["coeff"][cal]))
        params = (initial, p, gas, coeff, buf)
        base, ad = jax.device_get(tangent(*params))
        verify(np.isfinite(ad).all(), "tangent")
        print(name, base, ad, flush=True)
        for eps in (1e-6, 1e-4, 1e-2, 0.1):
            plus, minus = [np.array(direct(v, *params)) for v in (eps, -eps)]
            true_plus, true_minus = [observed(v) for v in (eps, -eps)]
            if eps >= 1e-2:
                for d, val in ((0, base), (eps, plus), (-eps, minus)):
                    (r,) = [r for r in trials if r["mode"] == name and float(r["delta"]) == d and r["month"] == "3"]
                    np.testing.assert_allclose(val, [float(r["gpp"]), float(r["npp"])], rtol=0, atol=1e-8)
            for j, field in enumerate(("GPP", "NPP")):
                rows.append(
                    dict(
                        mode=name,
                        eps=eps,
                        field=field,
                        base=base[j],
                        ad=ad[j],
                        fd=(plus[j] - minus[j]) / (2 * eps),
                        plus=plus[j] - base[j],
                        minus=minus[j] - base[j],
                        teacher=(true_plus[j] - true_minus[j]) / (2 * eps),
                    )
                )
    write_csv(args.output / "gradients.csv", rows)
    report = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        trial=sha(audit),
        teacher=sha((args.transfer / "run.json").read_bytes()),
        cpu_s=time.process_time(),
        seconds=time.perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        python=sys.executable,
        jax=jax.__version__,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "delivery", "observed", "archive", "inputs", "transfer", "trial", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=6)
    run(cli.parse_args())
