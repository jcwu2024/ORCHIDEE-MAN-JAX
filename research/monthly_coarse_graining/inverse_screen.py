"""Replay VCMAX25 candidates for two matched windows and retain stock as well as flux responses."""

import argparse
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .memory_swap import D, load_packet, weights
from .paired_cost import pin
from .threshold_events import inputs, segment, start

GRID = (-0.1, -0.01, 0.0, 0.01, 0.1)
CHECK = (-0.0001, 0.0001)
SOURCES = ("GPP", "NPP", "AGB", "BGB")


def collapse(days, ends):
    """Partition days [2,...,end] into flux totals and closing biomass, without day one."""
    import numpy as np

    v = np.asarray(days)
    verify(v.shape == (ends[-1] - 1, 4) and np.isfinite(v).all(), "day coverage")
    records = []
    for a, b in zip((1, *ends[:-1]), ends, strict=True):
        verify(b > a, "date order")
        records.append(np.r_[v[a - 1 : b - 1, :2].sum(0), v[b - 2, 2:]])
    return np.array(records)


def run(args):
    tic = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import write_csv
    from .causal_compare import read
    from .causal_data import from_v6, start_from_fields
    from .causal_water import column
    from .exchange import advance_month

    base = args.root / "outputs/research/monthly_coarse_graining"
    args.capture = base / "threshold_20261218"
    args.panel = base / "exchange_20261217/panel"
    args.delivery = base / "delivery_20261217"
    args.inputs = base / "memory_20261217/inputs"
    teacher_dir = base / "causal_20261217/teacher"
    receipt = json.loads((teacher_dir / "run.json").read_bytes())
    packets = (args.inputs / "run.json").read_bytes()
    verify(sha(packets) == receipt["inputs"], "day one")
    (_, dz, zz, p2, gas2, template, c), (state2, met2), (_, _, full), audit = inputs(args, 365)
    x, dy, zy, _, p, gas, _, _, entry = from_v6(args, 1, 1962)
    np.testing.assert_array_equal((dy, zy), (dz, zz))
    np.testing.assert_array_equal(p, p2)
    packet = load_packet(args, json.loads(packets), 100, 1).fields_by_component
    s = start_from_fields(packet)
    state, met = start(s, lambda k: float(np.asarray(packet[D][k]).ravel()[-1]), x, 1)
    trial = base / "exchange_20261217/trial"
    ref = json.loads((trial / "run.json").read_bytes())
    verify(entry == ref["init"] and ref["teacher"] == sha((teacher_dir / "run.json").read_bytes()), "1962")
    control = read(trial / "months.csv")
    probe = args.capture / "probe"
    prior = json.loads((probe / "run.json").read_bytes())
    verify(
        prior["ledger"] == full["control"]["ledger"] and prior["parameters"][0] == receipt["parameter"] == p[3], "2002"
    )
    dry = read(probe / "daily.csv")
    check = read(args.capture / "student/daily.csv")
    fn = jax.jit(advance_month(column(dz, zz, with_tile=True), template, dz, weights(dz)))
    rows = []
    costs = []
    bounds = []
    segment(fn, state, p, gas, c, met, 1, 31)
    for year, initial, weather, climate, ends in [
        (1962, state, met, gas, (31, 59, 90)),
        (2002, state2, met2, gas2, (15,)),
    ]:
        for delta in (0.0, -0.1, -0.01, 0.01, 0.1, *CHECK):
            if year == 1962:
                path = teacher_dir / f"arm_{delta}.csv"
                verify(sha(path.read_bytes()) == receipt["arms"][path.name], "teacher")
                target = read(path)
            else:
                target = [r for r in dry if float(r["delta"]) == delta]
            verify(
                [int(r["day"]) for r in target] == list(range(2, ends[-1] + 1))
                and all(float(r["delta"]) == delta for r in target),
                "days",
            )
            truth = collapse([[float(r[k]) for k in SOURCES] for r in target], ends)
            current = initial
            out = []
            cpu = time.process_time()
            for a, b in zip((1, *ends[:-1]), ends, strict=True):
                current, y = segment(fn, current, p * [1, 1, 1, 1 + delta], climate, c, weather, a, b)
                out.append(y)
            costs.append(dict(year=year, delta=delta, cpu=time.process_time() - cpu))
            y = np.concatenate(out)
            pred = collapse(y[:, [0, 5, 10, 11]], ends)
            bounds.append(abs(y[:, 7:9]).max(0))
            if year == 1962 and delta in GRID:
                past = [r for r in control if r["mode"] == "free" and float(r["delta"]) == delta]
                np.testing.assert_allclose(
                    pred[:, :2], [[float(r[k]) for k in ("gpp", "npp")] for r in past], rtol=0, atol=1e-8
                )
            if year == 2002:
                past = [r for r in check if r["mode"] == "exchange" and float(r["delta"]) == delta]
                np.testing.assert_allclose(
                    y[:, [0, 5]], [[float(r[k]) for k in ("GPP", "NPP")] for r in past], rtol=0, atol=1e-8
                )
            for i, day in enumerate(ends):
                rows.append(
                    dict(
                        year=year,
                        day=day,
                        delta=delta,
                        **dict(zip(SOURCES, truth[i], strict=True)),
                        **dict(zip(["pred_" + k for k in SOURCES], pred[i], strict=True)),
                    )
                )
            print(year, delta, pred[-1], round(costs[-1]["cpu"], 3), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "responses.csv", rows)
    write_csv(args.output / "costs.csv", costs)
    info = dict(
        command=sys.argv,
        python=sys.executable,
        jax=jax.__version__,
        cpu_s=time.process_time(),
        seconds=time.perf_counter() - tic,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        source=sha(Path(__file__).read_bytes()),
        kernel=sha(Path(__file__).with_name("exchange.py").read_bytes()),
        bounds=np.max(bounds, axis=0).tolist(),
        audit=audit,
        calibration=59,
        inputs=sha(packets),
        entry=entry,
        teacher=ref["teacher"],
        probe=sha((probe / "daily.csv").read_bytes()),
        ledger=prior["ledger"],
        responses=sha((args.output / "responses.csv").read_bytes()),
    )
    (args.output / "run.json").write_text(json.dumps(info, allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
