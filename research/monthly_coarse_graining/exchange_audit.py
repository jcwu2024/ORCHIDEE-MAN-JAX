"""Single-core calibration and common-start parameter response diagnostics."""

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

    from .audit_v6 import EDGES, write_csv
    from .canopy_cost import capture, prepare
    from .causal_compare import GRID, read, recover, vector
    from .causal_data import from_v6, packet, prepare_year
    from .causal_water import column
    from .delivery_capture import sha, verify
    from .delivery_feedback import load_pair
    from .exchange import Air, advance_month, fit_energy, wind_at_2m
    from .memory_swap import D, load_packet, weights

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "cpu")
    tic = time.perf_counter()
    x, dz, zz, _, p, gas, _, _, initial = from_v6(args, 1, 1962)
    w = weights(dz)
    frames, _, _, _, template_hash = capture(args.root)
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    month = jax.jit(advance_month(column(dz, zz, with_tile=True), template, dz, w))
    f, _, rec = load_pair(args.delivery / "control", args.observed, "109", 100)
    teacher = (args.transfer / "run.json").read_bytes()
    info = json.loads(teacher)
    meta = (args.inputs / "run.json").read_bytes()
    verify(info["inputs"] == sha(meta), "same initial state")
    truth = {}
    for delta in GRID:
        file = args.transfer / f"arm_{delta}.csv"
        verify(sha(file.read_bytes()) == info["arms"][file.name], "teacher")
        truth[delta] = vector(read(file))
    coeff = {n: fit_energy(x, f, n) for n in [59, 95]}

    def start(s, field):
        a = Air(field("qsintveg"), field("rstruct"), field("evap_bare_lim"), s.humidity)
        sat = float(en.qsat_moisture_qsatcalc(np.array([field("temp_sol")]), np.array([field("pb")]))[0])
        return (s, a, sat), field("z0m")

    h = load_packet(args, json.loads(meta), 100, 1).fields_by_component[D]

    def field(k):
        return x[1, 0, 1] if k == "pb" else float(np.asarray(h[k]).ravel()[-1])

    s0, z0 = start(packet(args, 100, 1), field)
    rows, fits, cases, sources = [], [], [], []

    def simulate(s, rough, met, param, climate, cal, flags, end):
        y = met[:end].copy()
        y[:, :, 5] = np.array(wind_at_2m(y[:, :, 5], rough))
        weather = np.zeros((end, 48, 14))
        weather[:, :, :9] = y
        if any(flags[:5]):
            verify(end == 90 and not args.panel, "intervention only")
            weather[:, :, 9:] = np.stack(
                [
                    f["wspeed"],
                    np.asarray(en.qsat_moisture_qsatcalc(f["surface_temp"].ravel(), f["pb"].ravel())).reshape(-1, 48),
                    f["wspeed"] * f["drag"],
                    f["qsat_new"],
                    f["limit"],
                ],
                axis=-1,
            )[:end]
        steps = []
        cpu = time.process_time()
        for a, b in zip(EDGES[:-1], EDGES[1:], strict=True):
            a = max(1, a)
            if a >= end:
                break
            buf = np.zeros((31, 48, 14))
            buf[: b - a] = weather[a:b]
            s, o = jax.device_get(month(s, param, climate, coeff[cal], buf, int(b - a), np.asarray(flags, dtype=float)))
            verify(np.isfinite(o).all() and abs(o[:, 7:9]).max() < 1e-8, "balance")
            steps.append(o[: b - a])
        return np.concatenate(steps), time.process_time() - cpu

    args.output.mkdir(parents=True, exist_ok=False)
    if not args.panel:
        for name, cal, flags in (
            ("free", 59, "000000"),
            ("wind", 59, "100000"),
            ("drag", 59, "101000"),
            ("heat", 59, "010100"),
            ("air", 59, "111100"),
            ("all", 59, "111110"),
            ("bounded", 59, "000001"),
            ("long", 95, "000000"),
        ):
            pred = {}
            for delta in GRID if name in ("free", "bounded", "long") else [0.0]:
                y, cpu = simulate(s0, z0, x, p * [1, 1, 1, 1 + delta], gas, cal, list(map(int, flags)), 90)
                pred[delta] = np.add.reduceat(y[:, [0, 5]], (0, 30, 58), axis=0)
                for i, (a, b) in enumerate(((1, 31), (31, 59), (59, 90)), 1):
                    data = y[a - 1 : b - 1]
                    q = data[:, :6].sum(0)
                    rows.append(
                        dict(
                            mode=name,
                            delta=delta,
                            month=i,
                            gpp=q[0],
                            tr=q[1],
                            ground=q[2],
                            bare=q[3],
                            wet=q[4],
                            npp=q[5],
                            target_gpp=truth[delta][i - 1, 0],
                            target_npp=truth[delta][i - 1, 1],
                            water=data[-1, 6],
                            min_store=data[:, 9].min(),
                            zero=int((data[:, 0] == 0).sum()),
                            mask=int((data[-1, 12:] > 0) @ (2 ** np.arange(11))),
                            c_res=abs(data[:, 7]).max(),
                            w_res=abs(data[:, 8]).max(),
                            run_cpu=cpu,
                        )
                    )
                print(name, delta, pred[delta][2], round(cpu, 3), flush=True)
            if len(pred) > 1:
                fits.extend(dict(mode=name, **r) for r in recover(truth, pred))
        write_csv(args.output / "months.csv", rows)
        write_csv(args.output / "recovery.csv", fits)
    else:
        for i in [1, 2]:
            for year in range(1967, 2003, 5):
                met, dy, zy, s, par, clim, d, mc, entry = from_v6(args, i, year)
                np.testing.assert_array_equal(dy, dz)
                np.testing.assert_array_equal(zy, zz)
                _, _, _, _, _, _, state = prepare_year(args, i, year)

                def field(k):
                    return met[1, 0, 1] if k == "pb" else float(state(D + "." + k)[1].ravel()[-1])

                s, rough = start(s, field)
                sources.append(entry)
                for cal in [59, 95]:
                    y, cpu = simulate(s, rough, met, par, clim, cal, [0] * 6, 365)
                    err = abs(
                        np.add.reduceat(
                            y[:, [0, 5]] - np.column_stack((d["GPP"][1:], d["NPP"][1:])),
                            np.maximum(0, EDGES[:-1] - 1),
                            axis=0,
                        )
                    ).sum(0)
                    mask = (d["nroot"][2:] > 0) @ (2 ** np.arange(11))
                    pred = (y[:, 12:] > 0) @ (2 ** np.arange(11))
                    cases.append(
                        dict(
                            site=entry["site"],
                            year=year,
                            cal=cal,
                            monthly_pct=100 * err[0] / d["GPP"][1:].sum(),
                            npp_abs=err[1],
                            mask_days=int((pred != mask).sum()),
                            zero_days=int(((y[:, 0] == 0) != (d["GPP"][1:] == 0)).sum()),
                            water_mae=abs((y[:, 6] - mc[2:] @ w)[EDGES[1:] - 2]).mean(),
                            min_store=y[:, 9].min(),
                            agb_error=y[-1, 10] - d["AGB"][-1],
                            bgb_error=y[-1, 11] - d["BGB"][-1],
                            run_cpu=cpu,
                        )
                    )
                print(i, year, round(time.process_time(), 2), flush=True)
        write_csv(args.output / "cases.csv", cases)
    report = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        kernel=sha(Path(__file__).with_name("exchange.py").read_bytes()),
        inputs=sources,
        init=initial,
        observed=rec["recorded"]["frames_sha256"],
        teacher=sha(teacher),
        template=template_hash,
        coeff=jax.tree.map(lambda v: v.tolist(), coeff),
        cpu_s=time.process_time(),
        seconds=time.perf_counter() - tic,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        python=sys.executable,
        jax=jax.__version__,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "delivery", "observed", "archive", "inputs", "transfer", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--panel", action="store_true")
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
