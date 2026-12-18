"""Run 2002 with the accepted physics, starting from the C108 2001 checkpoint."""

import argparse
import hashlib
import json
import pickle
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .delivery_capture import prepare, row_for, sha, transition, verify
from .delivery_observer import Observer
from .memory_inputs import runtime
from .memory_swap import H

SITE = "109.0-103.0"
CHECKPOINT = "25b3e3d8a684ff862123f52432e9dd8c6e67c17c5751ae4af156a413f5fa26f1"


def run(args):
    start = time.perf_counter()
    proc, ident = runtime(args)
    import numpy as np

    before = (
        args.root / "outputs/e8-17080612/results" / SITE / "compiled_checkpoints/paper_driver_2001_year_end_state.pkl"
    )
    blob = before.read_bytes()
    verify(sha(blob) == CHECKPOINT, "trusted checkpoint")
    saved = pickle.loads(blob)
    s = saved["state"]
    verify(
        saved["landpoint_id"] == SITE
        and saved["end_year"] == 2001
        and int(s.source_clock_runtime.last_applied_istp) == 718320,
        "restart",
    )
    prior = args.previous / "observed/109/100"
    meta = json.loads((prior / "run.json").read_bytes())
    deck = (prior / "used_run.def").read_bytes()
    verify(
        meta["site"] == SITE
        and sha(deck) == meta["deck_sha256"]
        and ident["source_sha256"] == meta["runtime"]["source_sha256"],
        "delivery",
    )
    with (args.root / "data/forcing/cruncep_twodeg_2002.nc").open("rb") as stream:
        forcing = hashlib.file_digest(stream, "sha256").hexdigest()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    receipt = dict(year=2002, site=SITE, parameter_readback=meta["parameters"])
    cfg, ctx, checks = prepare(args.root, dest, receipt, deck, 1.0)
    observer = Observer(exchange=True) if args.observe else None
    records = []
    packets = {}
    frames = {}
    print("starting", dest, time.process_time(), flush=True)
    with observer.installed() if observer else nullcontext(), (dest / "days.jsonl").open("x", encoding="utf8") as log:
        for day in range(1, 366):
            result = transition(cfg, ctx, s, 2002, day)
            verify(result.ready_for_day_end_state, day)
            if day == 1:
                ctx = result.prepared_context
            row = row_for(day, result, s)
            s = result.day_end_state
            verify(row["clock"] == 718320 + 48 * day, "clock")
            root = np.asarray(s.fields_by_component[H]["nroot"])[0, 13]
            row["mask"] = int((root > 0) @ (2 ** np.arange(11)))
            balance = (
                row["biomass"]
                - row["previous_carbon"]
                - row["NPP"]
                - row["co2_to_bm"]
                + row["bm_to_litter"]
                + row["turnover_daily"]
            )
            verify(abs(balance) < 1e-9, "live carbon")
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if observer:
                records.append(observer.finish(day, row["clock"], row))
                if day in (1, 5, 6, 7, 15, 31):
                    data = pickle.dumps(s, protocol=5)
                    (dest / f"d{day}.pkl").write_bytes(data)
                    packets[day] = sha(data)
                if day in (15, 365):
                    path = dest / f"frames_{day}.npz"
                    np.savez_compressed(path, **{k: np.stack([v[k] for v in records]) for k in records[0]})
                    frames[day] = sha(path.read_bytes())
            if day in (1, 5, 6, 7, 15, 31, 365) or day % 60 == 0:
                print(day, row["mask"], round(row["GPP"], 6), round(time.process_time(), 2), flush=True)
    report = dict(
        command=sys.argv,
        runtime=ident,
        python=sys.executable,
        source=sha(Path(__file__).read_bytes()),
        observer=sha(Path(__file__).with_name("delivery_observer.py").read_bytes()),
        checkpoint=CHECKPOINT,
        forcing=forcing,
        site=SITE,
        year=2002,
        **checks,
        packets=packets,
        frames=frames,
        ledger=sha((dest / "days.jsonl").read_bytes()),
        cpu_s=time.process_time(),
        seconds=time.perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (dest / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    cli.add_argument("--observe", action="store_true")
    run(cli.parse_args())
