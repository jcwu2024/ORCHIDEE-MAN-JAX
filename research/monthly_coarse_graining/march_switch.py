"""Cross the Jan-Feb history and March VCMAX25 without editing the initial state."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .delivery_capture import prepare, read_inputs, row_for, sha, transition, verify
from .paired_cost import pin
from .rain_timing import only_second


def run(args):
    proc = pin(args.cpu)
    os.environ.update(ORCHIDEE_REPO_ROOT=str(args.root), JAX_COMPILATION_CACHE_DIR=str(args.cache.resolve()))
    import jax.numpy as jnp
    import numpy as np

    from jax_orchidee.driver import orchestration as driver
    from jax_orchidee.runners.run_identity import runtime_identity

    from .audit_v6 import write_csv

    ident = runtime_identity()
    start = time.perf_counter()
    state0, receipt, deck, _ = read_inputs(args.root, "109", ident)
    args.output.mkdir(parents=True, exist_ok=False)
    records, summary = [], []
    checks = {}
    for first in (100, 110, 90):
        directory = args.output / str(first)
        directory.mkdir()
        cfg, ctx, check = prepare(args.root, directory, receipt, deck, first / 100)
        path = args.control / "109" / str(first)
        baseline = json.loads((path / "run.json").read_bytes())
        raw = (path / "daily.jsonl").read_bytes()
        verify(
            check["deck_sha256"] == baseline["deck_sha256"] and sha(raw) == baseline["daily_sha256"],
            "same ordinary run",
        )
        checks[first] = dict(deck=check["deck_sha256"], ledger=sha(raw))
        days = [json.loads(line) for line in raw.splitlines()]
        state = state0
        for d in range(1, 60):
            result = transition(cfg, ctx, state, 1962, d)
            verify(result.ready_for_day_end_state, d)
            if d == 1:
                ctx = result.prepared_context
            verify(row_for(d, result, state) == days[d - 1], ("history", d))
            state = result.day_end_state
        prior = driver._compiled_stomate_parameter_values(ctx)
        print("history checked", first, time.process_time(), flush=True)
        for march in (first, *[k for k in (100, 110, 90) if k != first]):
            value = receipt["parameter_readback"][0] * (march / 100)
            params = prior._replace(vcmax25=jnp.asarray(prior.vcmax25).at[13].set(value))
            y = state
            month = []
            for d in range(60, 91):
                result = driver.paper_1961_driver_later_day_runtime_result(
                    cfg,
                    previous_state=y,
                    year=1962,
                    day_index=d,
                    start_tstep=(d - 1) * 48,
                    prepared_context=ctx,
                    use_static_jit_daily_carbon=True,
                    use_compiled_sechiba_day=True,
                    compiled_stomate_parameter_values=params,
                )
                verify(result.ready_for_day_end_state, d)
                item = row_for(d, result, y)
                if first == march:
                    verify(item == days[d - 1], ("diagonal", first, d))
                verify(item["clock"] == 17520 + 48 * d, d)
                y = result.day_end_state
                end = y.fields_by_component
                root = np.asarray(end["hydrol_previous_step_state"]["nroot"])[0, 13]
                slow = end["slowproc_stomate_previous_step_state"]
                row = dict(
                    history=first,
                    march=march,
                    vc25=value,
                    vc_next=float(slow["assim_param"][0, 13, 0]),
                    shallow=int(only_second(root)),
                    **item,
                )
                records.append(row)
                month.append(row)
            verify(month[0]["GPP"] == days[59]["GPP"], "retained first day canopy")
            summary.append(
                dict(
                    history=first,
                    march=march,
                    gpp=sum(r["GPP"] for r in month),
                    npp=sum(r["NPP"] for r in month),
                    agb=month[-1]["AGB"],
                    bgb=month[-1]["BGB"],
                    first_shallow=next((r["day"] for r in month if r["shallow"]), None),
                )
            )
            print(summary[-1], round(time.process_time(), 1), flush=True)
    write_csv(args.output / "days.csv", records)
    write_csv(args.output / "summary.csv", summary)
    meta = dict(
        identity=ident,
        cmd=sys.argv,
        checkpoint=receipt["checkpoint_sha256"],
        checks=checks,
        script=sha(Path(__file__).read_bytes()),
        seconds=time.perf_counter() - start,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "control", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    run(parser.parse_args())
