"""March interventions at 109 on a shared forecast clock and weather."""

import csv
import json
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

from .delivery_capture import SLOW, digest_state, read_inputs, row_for, sha, transition, verify
from .memory_inputs import HISTORY, original, parser, runtime
from .rain_timing import only_second

H = "hydrol_previous_step_state"
D = "diffuco_previous_step_state"
F = "sechiba_finalize_state"
ROOT_KEYS = ("us", "humrel", "humrelv", "nroot", "vegstress")


def weights(dz):
    """Collect nodal coefficients of hydrol_soil, hydrol.f90 6302-6314."""
    import numpy as np

    dz = np.asarray(dz).reshape(11)
    verify(dz[0] == 0 and (dz[1:] > 0).all(), "node spacing")
    return (dz + np.r_[dz[1:], 0.0]) / 2


def storage(fields, w):
    import numpy as np

    h = fields[H]
    x = np.asarray(h["mc"])[0, :, 3]
    amount = w @ x + float(h["water2infilt"][0, 3])
    np.testing.assert_allclose(amount, fields[F]["tot_watsoil_beg"], atol=1e-7, rtol=0)
    return float(amount)


def inject(recipient, donor, mode, w, shift_mm=0.0):
    """Only change explicit restart fields. Partial replacements test sensitivities."""
    import jax.numpy as jnp
    import numpy as np

    a, b = recipient.fields_by_component, donor.fields_by_component
    out = {k: dict(v) for k, v in a.items()}

    def copy_keys(keys):
        for key in keys:
            for part in (H, D, F):
                if key in out[part]:
                    out[part][key] = b[part][key]

    if mode == "all":
        return replace(recipient, fields_by_component=b)
    if mode == "slow":
        from jax_orchidee.driver.orchestration import _sechiba_finalize_state_after_slowproc

        out[SLOW] = b[SLOW]
        for key in ("lai", "veget", "veget_max", "height", "frac_nobio", "tot_bare_soil"):
            out[D][key] = b[D][key]
        out[F] = _sechiba_finalize_state_after_slowproc(a[F], b[SLOW])
    elif mode == "hydrol":
        copy_keys(set(b[H]) | {"vegstress", "drysoil_frac", "tot_watsoil_beg", "tot_watveg_beg", "wtp", "liqwt_ratio"})
        out[H] = b[H]
    elif mode == "uptake":
        copy_keys(ROOT_KEYS)
    elif mode == "root":
        copy_keys(("nroot",))
    elif mode in ("profile", "deep", "upper", "shape", "joint", "shift"):
        # Same node indices in the liquid and total pools. All water here is liquid.
        for fields in (a, b):
            np.testing.assert_allclose(fields[H]["mc"][0, :, 3], fields[H]["mcl"][0, :, 3], atol=1e-12, rtol=0)
        for key in ("mc", "mcl"):
            x = np.array(a[H][key])
            if mode == "shift":
                verify(recipient is donor, "shift takes no donor profile")
                x[0, 9:, 3] += shift_mm / w[9:].sum()
                verify(((x[0, 9:, 3] > 0) & (x[0, 9:, 3] < 1)).all(), "water range")
            else:
                y = np.asarray(b[H][key])
                ix = slice(9, None) if mode in ("deep", "shape") else slice(None, 9) if mode == "upper" else slice(None)
                x[0, ix, 3] = y[0, ix, 3]
            if mode == "shape":
                # Restore the original 10+11 total by subtracting the mean offset.
                w2 = w[9:]
                original = np.asarray(a[H][key])[0, 9:, 3]
                x[0, 9:, 3] -= (w2 @ (x[0, 9:, 3] - original)) / w2.sum()
                verify((x[0, 9:, 3] > 0).all(), "negative water")
            out[H][key] = out[F][key] = jnp.asarray(x)
        delta = w @ (np.asarray(out[H]["mc"])[0, :, 3] - np.asarray(a[H]["mc"])[0, :, 3])
        out[F]["tot_watsoil_beg"] = a[F]["tot_watsoil_beg"] + delta
        if mode == "joint":
            copy_keys(ROOT_KEYS)
    else:
        raise ValueError(mode)
    return replace(recipient, fields_by_component=out)


def load_packet(args, meta, pct, d):
    raw = (args.inputs / str(pct) / f"d{d}.pkl").read_bytes()
    verify(sha(raw) == meta["arms"][str(pct)]["packets"][str(d)], "packet sha")
    state = pickle.loads(raw)
    _, daily = original(args.delivery, pct)
    verify(digest_state(state) == daily[d - 1]["state_sha256"], "unpacked packet")
    verify(int(state.source_clock_runtime.last_applied_istp) == 17520 + 48 * d, "anchor")
    return state


def plan():
    for pct in HISTORY:
        yield "all", 100, pct
    for mode in ("profile", "deep", "slow", "hydrol", "uptake", "upper", "root", "shape", "joint"):
        for pct in (110, 90):
            yield mode, 100, pct
    for mode in ("deep", "profile", "hydrol", "slow"):
        for pct in (110, 90):
            yield mode, pct, 100


def history_totals(delivery, meta):
    from .delivery_feedback import load_pair

    totals = {}
    for pct in HISTORY:
        f, _, check = load_pair(delivery / "control", delivery / "recorded", "109", pct)
        verify(check["control"]["daily_sha256"] == meta["arms"][str(pct)]["ledger"], "history")
        totals[pct] = dict(transpiration=float(f["transpir"][:59].sum()), frames=check["recorded"]["frames_sha256"])
    return totals


STEPS = (1.0, 0.1, 0.01, 0.001, 0.00001)


def experiments(days, totals, w):
    if not totals:
        for mode, i, j in plan():
            yield mode, i, j, 100, 0.0, inject(days[i], days[j], mode, w)
        return
    base = days[100]
    for j in HISTORY:
        yield "all", 100, j, j, 0.0, days[j]
    for j in (110, 90):
        diff = totals[100]["transpiration"] - totals[j]["transpiration"]
        changed = inject(base, base, "shift", w, diff)
        yield "water_only", 100, j, 100, diff, changed
        yield "slow_only", 100, j, j, 0.0, inject(base, days[j], "slow", w)
        yield "combined", 100, j, j, diff, inject(changed, days[j], "slow", w)
    for h in STEPS:
        for delta in (h, -h):
            yield "shift", 100, 100, 100, delta, inject(base, base, "shift", w, delta)


def run(args):
    proc, ident = runtime(args)
    import jax.numpy as jnp
    import numpy as np

    from jax_orchidee.driver import orchestration as driver

    from .audit_v6 import write_csv

    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    initial, receipt, deck, _ = read_inputs(args.root, "109", ident)
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

    # The source clock binds the original absolute path as well as the bytes.
    bound = args.inputs / "100" / "used_run.def"
    verify(bound.read_bytes() == deck, "archived baseline deck")
    cfg = args.root / "configs/orchidee_man_250919.yaml"
    ctx = driver.prepare_paper_1961_driver_context(
        cfg,
        year=1962,
        used_run_def_path=bound,
        reference_run_dir=resolve_paper_landpoint_reference(args.root, receipt["site"]).output_dir,
    )
    first = transition(cfg, ctx, initial, 1962, 1)
    verify(row_for(1, first, initial) == original(args.delivery, 100)[1][0], "restart")
    ctx = first.prepared_context
    meta = json.loads((args.inputs / "run.json").read_bytes())
    verify(sha(deck) == meta["arms"]["100"]["deck_sha256"], "base deck")
    w = weights(ctx.hydrol_dz_mm)
    days = {pct: load_packet(args, meta, pct, 59) for pct in HISTORY}
    base = days[100]
    with (args.delivery / "march/days.csv").open(encoding="utf8") as stream:
        refs = {(int(x["history"]), int(x["march"]), int(x["day"])): x for x in csv.DictReader(stream)}
    for pct, s in days.items():
        amount = storage(s.fields_by_component, w)
        print("storage", pct, amount, flush=True)
        for mode in {a[0] for a in plan()} | {"shift"}:
            same = inject(s, s, mode, w)
            verify(digest_state(same) == digest_state(s), ("self", mode, pct))
    prior = driver._compiled_stomate_parameter_values(ctx)
    totals = history_totals(args.delivery, meta) if args.budget else {}
    rows, summary = [], []
    with (args.output / "progress.jsonl").open("x", encoding="utf8") as log:
        for mode, i, j, march, shift_mm, swapped in experiments(days, totals, w):
            tic = time.perf_counter()
            value = receipt["parameter_readback"][0] * (march / 100)
            params = prior._replace(vcmax25=jnp.asarray(prior.vcmax25).at[13].set(value))
            s = replace(base, fields_by_component=swapped.fields_by_component)
            fields = s.fields_by_component
            water = storage(fields, w)
            if totals and mode != "all":
                np.testing.assert_allclose(water - storage(base.fields_by_component, w), shift_mm, atol=1e-10, rtol=0)
            initial_h = float(fields[D]["humrel"][0, 13])
            initial_c = float(np.asarray(fields[SLOW]["biomass"])[0, 13].sum())
            month = []
            for d in range(60, 91):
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
                verify(result.ready_for_day_end_state, (mode, d))
                item = row_for(d, result, s)
                verify(item["clock"] == 17520 + 48 * d, "clock")
                if mode == "all":
                    ref = refs[j, march, d]
                    verify(
                        item["state_sha256"] == ref["state_sha256"]
                        and all(item[k] == float(ref[k]) for k in ("GPP", "NPP", "AGB", "BGB")),
                        ("control", j, d),
                    )
                reserve = float(s.fields_by_component[SLOW]["biomass"][0, 13, 7, 0])
                s = result.day_end_state
                end = s.fields_by_component
                root = np.asarray(end[H]["nroot"])[0, 13]
                verify((root >= 0).all() and abs(root.sum() - 1) < 1e-12, "root weights")
                residual = (
                    item["biomass"]
                    - item["previous_carbon"]
                    - item["NPP"]
                    - item["co2_to_bm"]
                    + item["turnover_daily"]
                    + item["bm_to_litter"]
                )
                verify(abs(residual) < 1e-9, (mode, d, "carbon"))
                row = dict(
                    mode=mode,
                    recipient=i,
                    donor=j,
                    march=march,
                    shift_mm=shift_mm,
                    water=storage(end, w),
                    root_mask=sum(1 << int(k) for k in np.flatnonzero(root > 0)),
                    layers=int((root > 0).sum()),
                    shallow=int(only_second(root)),
                    reserve_start=reserve,
                    reserve_end=float(end[SLOW]["biomass"][0, 13, 7, 0]),
                    residual=residual,
                    **item,
                )
                rows.append(row)
                month.append(row)
            score = dict(
                mode=mode,
                recipient=i,
                donor=j,
                march=march,
                shift_mm=shift_mm,
                initial_water=water,
                initial_h=initial_h,
                initial_c=initial_c,
                gpp=sum(x["GPP"] for x in month),
                npp=sum(x["NPP"] for x in month),
                agb=month[-1]["AGB"],
                bgb=month[-1]["BGB"],
                final_water=month[-1]["water"],
                shallow=next((x["day"] for x in month if x["shallow"]), None),
                seconds=time.perf_counter() - tic,
            )
            summary.append(score)
            print(json.dumps(score), file=log, flush=True)
            print(mode, i, j, round(score["gpp"], 6), score["shallow"], round(time.process_time(), 2), flush=True)
    write_csv(args.output / "days.csv", rows)
    write_csv(args.output / "summary.csv", summary)
    info = dict(
        runtime=ident,
        totals=totals,
        weights=w.tolist(),
        command=sys.argv,
        script=sha(Path(__file__).read_bytes()),
        inputs=sha((args.inputs / "run.json").read_bytes()),
        march=sha((args.delivery / "march/days.csv").read_bytes()),
        seconds=time.perf_counter() - start,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--budget", action="store_true", help="test transpiration and perturb storage")
    run(cli.parse_args())
