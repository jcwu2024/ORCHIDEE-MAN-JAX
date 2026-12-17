"""Time-ordered evaluation against both delivery dynamics and v6 diagnostics."""

import argparse
import json
import sys
import time
from pathlib import Path

from .paired_cost import pin


def pack(met, override=None):
    import numpy as np

    if not 1 <= len(met) <= 31 or met.shape[1:] != (48, 9):
        raise ValueError("month layout")
    buf = np.zeros((31, 48, 11))
    buf[: len(met), :, :9] = met
    if override is not None:
        buf[: len(met), :, 9:] = override
    return buf


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import EDGES, write_csv
    from .canopy_cost import capture, prepare
    from .causal_data import calibrate, from_v6, packet, surface
    from .causal_water import column, make_month
    from .delivery_capture import sha, verify
    from .delivery_feedback import load_pair
    from .memory_swap import weights

    start = time.perf_counter()
    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "platform")
    x, dz, zz, _, p, climate, _, _, init = from_v6(args, 1, 1962)
    frames, _, _, _, source = capture(args.root)
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    control = args.delivery / "control"
    rec = args.delivery / "recorded"
    f, _, info = load_pair(control, rec, "109", 100)
    for k, n in (("t2m", 0), ("pb", 1), ("qair", 2), ("swdown", 3), ("rain", 6), ("temp_growth", 8)):
        np.testing.assert_allclose(x[1:95, :, n], f[k][1:], rtol=0, atol=1e-8, err_msg=k)
    verify(np.all(f["ca"] == climate[1]), "CO2")
    w = weights(dz)
    step = column(dz, zz)
    coeff, check = calibrate(step, template, x, w, f, climate, 59)
    print(check, flush=True)
    advance = make_month(step, template, w)
    month = jax.jit(advance)
    days, months, sources = [], [], [init]

    def rollout(
        label, s, param, weather, gas, ref, mc, begin, end, teacher=None, flags=(False, False), pct=100, cap=np.inf
    ):
        before = time.perf_counter()
        for m, (first, last) in enumerate(zip(EDGES[:-1], EDGES[1:], strict=True), 1):
            lo, hi = max(first, begin), min(last, end)
            if lo >= hi:
                continue
            extra = None if teacher is None else teacher[lo - 1 : hi - 1]
            inp = pack(weather[lo:hi], extra)
            tic = time.perf_counter()
            s, out = jax.device_get(month(s, param, gas, coeff, inp, int(hi - lo), np.array([*flags, cap])))
            took = time.perf_counter() - tic
            q = out["frames"][: hi - lo]
            verify(all(np.isfinite(v).all() for v in jax.tree.leaves(out)), (label, m, "finite"))
            residual = abs(out["residual"]).max()
            verify(residual < 1e-8, (label, m, "carbon"))
            verify(abs(q[:, :, 7]).max() < 1e-8, (label, m, "soil water"))
            g = q[:, :, 0].sum(1)
            truth = ref["GPP"][lo:hi]
            roots = out["roots"][: hi - lo]
            verify(not ((roots[1:] > 0) & (roots[:-1] == 0)).any(), "support reopened")
            months.append(
                dict(
                    label=label,
                    pct=pct,
                    month=m,
                    days=hi - lo,
                    gpp=g.sum(),
                    target=truth.sum(),
                    npp=out["npp"].sum(),
                    true_npp=ref["NPP"][lo:hi].sum(),
                    tr=q[:, :, 1].sum(),
                    water=w @ s.soil.mc,
                    true_water=mc[hi - 1] @ w,
                    zero=int((g == 0).sum()),
                    true_zero=int((truth == 0).sum()),
                    zero_error=int(((g == 0) != (truth == 0)).sum()),
                    daily_abs=abs(g - truth).sum(),
                    carbon_error=residual,
                    water_error=abs(q[:, :, 7]).max(),
                    seconds=took,
                )
            )
            for k, i in enumerate(range(lo, hi)):
                days.append(
                    dict(
                        label=label,
                        pct=pct,
                        day=i + 1,
                        gpp=g[k],
                        true_gpp=truth[k],
                        npp=out["npp"][k],
                        true_npp=ref["NPP"][i],
                        water=out["mc"][k] @ w,
                        true_water=mc[i] @ w,
                        tr=q[k, :, 1].sum(),
                        net=q[k, :, 2].sum(),
                        drain=q[k, :, 5].sum(),
                        runoff=q[k, :, 6].sum(),
                        h=q[k, :, 3].mean(),
                        lai=out["lai"][k],
                        vc=out["vc"][k],
                        agb=out["mass"][k, 0],
                        bgb=out["mass"][k, 1],
                        true_agb=ref["AGB"][i],
                        true_bgb=ref["BGB"][i],
                        mask=sum(1 << int(j) for j in np.flatnonzero(roots[k] > 0)),
                    )
                )
        print(
            label,
            pct,
            round(time.perf_counter() - before, 3),
            round(months[-1]["gpp"], 3),
            round(months[-1]["target"], 3),
            flush=True,
        )

    def get(pct):
        t, ref, source_info = load_pair(control, rec, "109", pct)
        vc, slope, alloc, res = source_info["control"]["parameters"]
        np.testing.assert_allclose([alloc, res, slope, vc], p * [1, 1, 1, pct / 100])
        sources.append(dict(pct=pct, digest=source_info["recorded"]["frames_sha256"]))
        return t, ref, np.array([alloc, res, slope, vc])

    for pct in (100, 110, 90):
        t, ref, param = get(pct)
        mc = t["liquid"][:, -1]
        s = packet(args, pct, 1)
        rollout("free", s, param, x, climate, ref, mc, 1, 95, pct=pct)
        rollout("rain", s, param, x, climate, ref, mc, 1, 95, pct=pct, cap=x[1:59, :, 6].max())
        rollout("march", packet(args, pct, 59), param, x, climate, ref, mc, 59, 90, pct=pct)
    switches = np.genfromtxt(args.delivery / "march/days.csv", names=True, dtype=None, delimiter=",", encoding="utf8")
    start_march = packet(args, 100, 59)
    for pct in (90, 100, 110):
        v = switches[(switches["history"] == 100) & (switches["march"] == pct)]
        np.testing.assert_array_equal(v["day"], np.arange(60, 91))
        # Only the fluxes and stocks have a matching reference in this intervention.
        targets = {k: np.r_[np.zeros(59), v[k]] for k in ("GPP", "NPP", "AGB", "BGB")}
        rollout(
            "switch",
            start_march,
            p * [1, 1, 1, pct / 100],
            x,
            climate,
            targets,
            np.full((90, 11), np.nan),
            59,
            90,
            pct=pct,
        )
    t, ref, param = get(100)
    _, tr, net, diag = surface(step, w, t, 95)
    known = np.stack((net, tr), axis=-1).reshape(-1, 48, 2)
    for name, flags in (("net", (True, False)), ("tr", (False, True)), ("both", (True, True))):
        rollout(name, packet(args, 100, 1), param, x, climate, ref, t["liquid"][:, -1], 1, 95, known, flags)
    for i, year in ((1, 1962), (1, 1963), (1, 1964), (1, 1990), (2, 1963), (2, 1964)):
        weather, dy, zy, s, par, gas, d, mc, entry = from_v6(args, i, year)
        np.testing.assert_array_equal(dy, dz)
        np.testing.assert_array_equal(zy, zz)
        sources.append(entry)
        data = dict(d, AGB=d["AGB"][1:], BGB=d["BGB"][1:])
        rollout(f"v6_{i}_{year}", s, par, weather, gas, data, mc[1:], 1, 365)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "days.csv", days)
    write_csv(args.output / "months.csv", months)
    meta = dict(
        command=sys.argv,
        template=source,
        calibration=check,
        switch_sha=sha((args.delivery / "march/days.csv").read_bytes()),
        surface=diag,
        coefficients=[v.tolist() for v in coeff],
        inputs=sources,
        control=info["recorded"]["frames_sha256"],
        jax=jax.__version__,
        python=sys.executable,
        source=sha(Path(__file__).read_bytes()),
        seconds=time.perf_counter() - start,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "delivery", "archive", "inputs", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
