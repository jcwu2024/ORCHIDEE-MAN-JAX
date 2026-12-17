"""Resolve local inverse ambiguity at 109 and forward transfer to the 359 wet window."""

import argparse
import json
import sys
import time
from pathlib import Path

from .paired_cost import pin


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from jax_orchidee.sechiba import enerbil as en

    from .audit_v6 import write_csv
    from .canopy_cost import capture, prepare
    from .causal_compare import read, vector
    from .causal_data import from_v6, packet, prepare_year
    from .causal_water import column
    from .delivery_capture import sha, verify
    from .delivery_feedback import load_pair
    from .exchange import Air, advance_month, wind_at_2m
    from .memory_swap import D, load_packet, weights

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "cpu")
    start = time.perf_counter()
    raw = (args.trial / "run.json").read_bytes()
    prev = json.loads(raw)
    x, dz, zz, _, p, gas, _, _, init = from_v6(args, 1, 1962)
    frames, _, _, _, source = capture(args.root)
    verify(prev["template"] == source and prev["init"] == init, "same initialization")
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    month = jax.jit(advance_month(column(dz, zz, with_tile=True), template, dz, weights(dz)))
    coeff = tuple(map(np.array, prev["coeff"]["95"]))
    teacher = json.loads((args.transfer / "run.json").read_bytes())

    def state(s, field, met):
        a = Air(field("qsintveg"), field("rstruct"), field("evap_bare_lim"), s.humidity)
        sat = float(en.qsat_moisture_qsatcalc(np.array([field("temp_sol")]), np.array([met[1, 0, 1]]))[0])
        met[:, :, 5] = wind_at_2m(met[:, :, 5], field("z0m"))
        return s, a, sat

    def forecast(current, par, gas, met, periods):
        results = []
        for a, b in periods:
            buf = np.zeros((31, 48, 14))
            buf[: b - a, :, :9] = met[a:b]
            current, y = jax.device_get(month(current, par, gas, coeff, buf, int(b - a), np.zeros(6)))
            verify(np.isfinite(y).all() and abs(y[:, 7:9]).max() < 1e-8, "balance")
            results.append(y[:, [0, 5]].sum(0))
        return np.stack(results), y

    args.output.mkdir(parents=True, exist_ok=False)
    met, dy, zy, s, par, clim, d, _, entry = from_v6(args, 2, 1963)
    np.testing.assert_array_equal(dy, dz)
    np.testing.assert_array_equal(zy, zz)
    *_, daily = prepare_year(args, 2, 1963)
    wet = state(s, lambda k: float(daily(D + "." + k)[1].ravel()[-1]), met)
    transfer = []
    for pct in (100, 90, 110):
        f, ref, meta = load_pair(args.delivery / "control", args.delivery / "recorded", "359", pct)
        factor = pct / 100
        for key, value in [
            ("liquid", s.soil.mc),
            ("roots", s.soil.roots),
            ("uptake", s.soil.us),
        ]:
            np.testing.assert_allclose(f[key][0, -1], value, atol=1e-10, rtol=0)
        np.testing.assert_allclose(s.humidity, f["qsurf"][1, 0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(s.vc * factor, f["vcmax"][1, 0], atol=1e-10, rtol=0)
        if pct == 100:
            for key in ("GPP", "NPP"):
                np.testing.assert_allclose(d[key][:7], ref[key], atol=1e-10, rtol=0)
        result, _ = forecast((s._replace(vc=s.vc * factor), *wet[1:]), par * [1, 1, 1, factor], clim, met, [(1, 7)])
        transfer.append(
            dict(
                pct=pct,
                gpp=result[0, 0],
                npp=result[0, 1],
                true_gpp=ref["GPP"][1:].sum(),
                true_npp=ref["NPP"][1:].sum(),
                ledger=meta["control"]["daily_sha256"],
            )
        )
    write_csv(args.output / "wet.csv", transfer)
    print(transfer, flush=True)
    records = (args.inputs / "run.json").read_bytes()
    verify(teacher["inputs"] == sha(records), "restart")
    h = load_packet(args, json.loads(records), 100, 1).fields_by_component[D]
    baseline = state(packet(args, 100, 1), lambda k: float(np.asarray(h[k]).ravel()[-1]), x)
    truth = {}
    for delta in (-0.01, 0.0, 0.01):
        path = args.transfer / f"arm_{delta}.csv"
        verify(sha(path.read_bytes()) == teacher["arms"][path.name], "teacher")
        truth[delta] = vector(read(path))
    grid = []
    for j in range(-20, 21):
        delta = j / 1000
        v, y = forecast(baseline, p * [1, 1, 1, 1 + delta], gas, x, [(1, 31), (31, 59), (59, 90)])
        grid.append(
            dict(
                delta=delta,
                gpp=v[-1, 0],
                npp=v[-1, 1],
                zero=int((y[:, 0] == 0).sum()),
                mask=int((y[-1, 12:] > 0) @ (2 ** np.arange(11))),
                **{f"loss_{k}": np.sum((v - goal) ** 2) for k, goal in truth.items()},
            )
        )
        if j % 10 == 0:
            print(j, v[-1], round(time.process_time(), 1), flush=True)
    write_csv(args.output / "grid.csv", grid)
    report = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        trial=sha(raw),
        wet=entry,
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
    for key in ("root", "delivery", "archive", "inputs", "transfer", "trial", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=6)
    run(cli.parse_args())
