"""Local parameter probes at 109/2002, inheriting the same day-one canopy."""

import json
import pickle
import time
from pathlib import Path

from .delivery_capture import prepare, row_for, sha, transition, verify
from .memory_inputs import runtime
from .memory_swap import D, H, weights
from .threshold_capture import CHECKPOINT, SITE
from .threshold_events import inputs, manifest, mask, parser, segment

DELTAS = (0.0, -0.01, 0.01, -0.0001, 0.0001, -0.10, 0.10)


def physical(args, ident):
    import jax.numpy as jnp
    import numpy as np

    from jax_orchidee.driver import orchestration as driver

    src = args.capture / "control"
    meta = json.loads((src / "run.json").read_bytes())
    ledger = (src / "days.jsonl").read_bytes()
    deck = (src / "used_run.def").read_bytes()
    verify(
        meta["runtime"]["source_sha256"] == ident["source_sha256"]
        and sha(ledger) == meta["ledger"]
        and sha(deck) == meta["deck_sha256"],
        "driver",
    )
    truth = [json.loads(r) for r in ledger.splitlines()]
    initial = (
        args.root / "outputs/e8-17080612/results" / SITE / "compiled_checkpoints/paper_driver_2001_year_end_state.pkl"
    ).read_bytes()
    verify(sha(initial) == CHECKPOINT == meta["checkpoint"], "restart")
    s = pickle.loads(initial)["state"]
    cfg, ctx, checks = prepare(
        args.root, args.output, dict(year=2002, site=SITE, parameter_readback=meta["parameters"]), deck, 1.0
    )
    first = transition(cfg, ctx, s, 2002, 1)
    ctx = first.prepared_context
    base = first.day_end_state
    verify(row_for(1, first, s) == {k: v for k, v in truth[0].items() if k != "mask"}, "first")
    params = driver._compiled_stomate_parameter_values(ctx)
    value = meta["parameters"][0]
    records = []
    for delta in DELTAS:
        par = params._replace(vcmax25=jnp.asarray(params.vcmax25).at[13].set(value * (1 + delta)))
        verify(float(par.vcmax25[13]) == value * (1 + delta), "VCMAX25")
        s = base
        for day in range(2, 16):
            result = driver.paper_1961_driver_later_day_runtime_result(
                cfg,
                previous_state=s,
                year=2002,
                day_index=day,
                start_tstep=(day - 1) * 48,
                prepared_context=ctx,
                use_static_jit_daily_carbon=True,
                use_compiled_sechiba_day=True,
                compiled_stomate_parameter_values=par,
            )
            verify(result.ready_for_day_end_state, day)
            item = row_for(day, result, s)
            s = result.day_end_state
            item["mask"] = int(mask(s.fields_by_component[H]["nroot"][0, 13]))
            verify(item["clock"] == 718320 + 48 * day, "clock")
            if delta == 0:
                verify(item == truth[day - 1], day)
            if day == 2:
                verify(item["GPP"] == truth[1]["GPP"], "inherited")
            residual = (
                item["biomass"]
                - item["previous_carbon"]
                - item["NPP"]
                - item["co2_to_bm"]
                + item["turnover_daily"]
                + item["bm_to_litter"]
            )
            verify(abs(residual) < 1e-9, "carbon")
            records.append(dict(mode="driver", delta=delta, **item))
        print(delta, item["mask"], np.sum([r["GPP"] for r in records[-14:]]), time.process_time(), flush=True)
    return records, dict(driver=ident, ledger=meta["ledger"], checkpoint=CHECKPOINT, **checks)


def student(args):
    import jax
    import numpy as np

    from .causal_water import column
    from .exchange import advance_month
    from .threshold_energy import calibrate
    from .threshold_panel import heat_start

    (x, dz, zz, p, gas, template, c), (state, met), (_, f, info), audit = inputs(args, 365)
    heat, cal = calibrate(args)
    blob = (args.capture / "recorded/d1.pkl").read_bytes()
    verify(sha(blob) == info["recorded"]["packets"]["1"], "packet")
    fields = pickle.loads(blob).fields_by_component[D]

    def field(k):
        return float(np.asarray(fields[k]).ravel()[-1])

    step = column(dz, zz, with_tile=True)
    records = []
    for thermal in (False, True):
        mode = "heat" if thermal else "exchange"
        fn = jax.jit(advance_month(step, template, dz, weights(dz), heat_balance=thermal, trace=True))
        initial, coeff = heat_start(state, field, heat) if thermal else (state, c)
        weather = np.pad(met[:15], ((0, 0), (0, 0), (0, 6)))
        for delta in DELTAS:
            _, y = segment(fn, initial, p * [1, 1, 1, 1 + delta], gas, coeff, weather, 1, 15)
            if delta == 0:
                baseline = y[0, 0]
                z = y[:, 23:].reshape(-1, 44)
                np.save(args.output / f"{mode}.npy", z)
                actual = mask(f["roots"][1:15]).ravel()
                bad = np.flatnonzero(mask(z[:, 21:32]) != actual)
                audit[mode] = dict(wrong=int(len(bad)), first=(int(bad[0]) + 49 if len(bad) else None))
            verify(y[0, 0] == baseline, "canopy")
            for day, row in enumerate(y, 2):
                records.append(dict(mode=mode, delta=delta, day=day, GPP=row[0], NPP=row[5], mask=mask(row[12:23])))
            print(mode, delta, records[-1]["mask"], y[:, 0].sum(), flush=True)
    return records, dict(
        **audit, calibration=cal, energy=sha(Path(__file__).with_name("threshold_energy.py").read_bytes())
    )


def run(args):
    tic = time.perf_counter()
    proc, ident = runtime(args)
    from .audit_v6 import write_csv

    args.output.mkdir(parents=True, exist_ok=False)
    rows, checks = student(args) if args.student else physical(args, ident)
    write_csv(args.output / "daily.csv", rows)
    totals = []
    for mode in dict.fromkeys(r["mode"] for r in rows):
        for d in DELTAS:
            arm = [r for r in rows if r["mode"] == mode and r["delta"] == d]
            verify(len(arm) == 14, mode)
            totals.append(
                dict(
                    mode=mode,
                    delta=d,
                    gpp=sum(r["GPP"] for r in arm),
                    npp=sum(r["NPP"] for r in arm),
                    mask7=arm[5]["mask"],
                    mask15=arm[-1]["mask"],
                )
            )
    write_csv(args.output / "cases.csv", totals)
    manifest(args, proc, tic, **checks)


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--student", action="store_true")
    cli.add_argument("--cache", type=Path, required=True)
    run(cli.parse_args())
