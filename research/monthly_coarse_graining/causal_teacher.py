"""Matched control and VCMAX25 perturbations in the ordinary delivery driver from day one."""

import json
import sys
import time
from pathlib import Path

from .delivery_capture import read_inputs, row_for, sha, transition, verify
from .memory_inputs import original, parser, runtime
from .memory_swap import H, load_packet, storage, weights

STEPS = (1e-2, 1e-4, 1e-6, 0.1)


def run(args):
    tic = time.perf_counter()
    proc, ident = runtime(args)
    import jax.numpy as jnp
    import numpy as np

    from jax_orchidee.driver import orchestration as driver
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

    from .audit_v6 import write_csv

    initial, receipt, deck, _ = read_inputs(args.root, "109", ident)
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = (args.inputs / "run.json").read_bytes()
    meta = json.loads(inputs)
    old, ledger = original(args.delivery, 100)
    bound = args.inputs / "100" / "used_run.def"
    verify(bound.read_bytes() == deck and sha(deck) == old["deck_sha256"], "deck")
    verify(old["daily_sha256"] == meta["arms"]["100"]["ledger"], "baseline")
    base = load_packet(args, meta, 100, 1)
    cfg = args.root / "configs/orchidee_man_250919.yaml"
    ctx = driver.prepare_paper_1961_driver_context(
        cfg,
        year=1962,
        used_run_def_path=bound,
        reference_run_dir=resolve_paper_landpoint_reference(args.root, receipt["site"]).output_dir,
    )
    first = transition(cfg, ctx, initial, 1962, 1)
    verify(row_for(1, first, initial) == ledger[0], "restart")
    ctx = first.prepared_context
    w = weights(ctx.hydrol_dz_mm)
    prior = driver._compiled_stomate_parameter_values(ctx)
    value = receipt["parameter_readback"][0]
    verify(float(prior.vcmax25[13]) == value, "control parameter")
    rows = []
    with (args.output / "progress.jsonl").open("x", encoding="utf8") as log:
        for delta in [0.0] + [v for h in STEPS for v in (h, -h)]:
            start = time.process_time()
            s = base
            params = prior._replace(vcmax25=jnp.asarray(prior.vcmax25).at[13].set(value * (1 + delta)))
            for d in range(2, 91):
                result = driver.paper_1961_driver_later_day_runtime_result(
                    cfg,
                    previous_state=s,
                    year=1962,
                    day_index=d,
                    start_tstep=(d - 1) * 48,
                    prepared_context=ctx,
                    use_static_jit_daily_carbon=True,
                    use_compiled_sechiba_day=True,
                    compiled_stomate_parameter_values=params,
                )
                verify(result.ready_for_day_end_state, (delta, d))
                item = row_for(d, result, s)
                verify(item["clock"] == 17520 + 48 * d, "clock")
                if not delta:
                    verify(item == ledger[d - 1], ("control", d))
                if d == 2:
                    verify(item["GPP"] == ledger[d - 1]["GPP"], "inherited canopy")
                s = result.day_end_state
                fields = s.fields_by_component
                root = np.asarray(fields[H]["nroot"])[0, 13]
                verify((root >= 0).all() and abs(root.sum() - 1) < 1e-12, "root weights")
                residual = (
                    item["biomass"]
                    - item["previous_carbon"]
                    - item["NPP"]
                    - item["co2_to_bm"]
                    + item["turnover_daily"]
                    + item["bm_to_litter"]
                )
                verify(abs(residual) < 1e-9, (delta, d, "carbon"))
                rows.append(
                    dict(
                        delta=delta,
                        water=storage(fields, w),
                        mask=int((root > 0) @ (2 ** np.arange(11))),
                        residual=residual,
                        **item,
                    )
                )
            march = rows[-31:]
            score = dict(
                delta=delta,
                gpp=sum(r["GPP"] for r in march),
                npp=sum(r["NPP"] for r in march),
                mask=march[-1]["mask"],
                cpu_s=time.process_time() - start,
            )
            print(json.dumps(score), file=log, flush=True)
            print(score, round(time.process_time(), 1), flush=True)
            write_csv(args.output / f"arm_{delta}.csv", rows[-89:])
    info = dict(
        runtime=ident,
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        python=sys.executable,
        inputs=sha(inputs),
        baseline=old["daily_sha256"],
        checkpoint=receipt["checkpoint_sha256"],
        weather=receipt["forcing_sha256"],
        deck=sha(deck),
        parameter=value,
        arms={p.name: sha(p.read_bytes()) for p in sorted(args.output.glob("arm_*.csv"))},
        seconds=time.perf_counter() - tic,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--inputs", type=Path, required=True)
    run(cli.parse_args())
