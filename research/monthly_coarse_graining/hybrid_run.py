"""Run a trusted local PFT14 bundle from its own restart, without teacher trajectories.

The ordinary first day owns DIM2 rebasing and native annual initialization.
The later days run either through the ordinary day driver for validation or
as compiled blocks carrying every physical restart field. Checkpoints support
continuation from a completed year. Inter-year AD is a separate validation.
"""

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path
from time import perf_counter, process_time

from .coupled_horizon import restore_weights
from .delivery_capture import NAMES, SLOW, digest_state, prepare, row_for, sha, transition, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .hybrid_inputs import checked
from .hybrid_window import LIVE
from .memory_inputs import runtime

CARBON = ("biomass", "co2_to_bm", "bm_to_litter", "turnover_daily")
FIELDS = (*NAMES, "resp_maint", "resp_growth", *CARBON)
SOURCES = (
    *LIVE,
    "hybrid_run",
    "hybrid_inputs",
    "hybrid_block",
    "hybrid_check",
    "retained_joint",
    "retained_joint_gradient",
    "memory_inputs",
    "fit_water",
    "fit_horizon",
)


def schedule(counts, block):
    verify(counts and all(n == 365 for n in counts[:-1]) and 1 <= counts[-1] <= 365, "incomplete intermediate year")
    verify(0 <= block <= 364, "block length")
    return [tuple(min(block, n - a) for a in range(1, n, block)) if block else () for n in counts]


def daily(result):
    import jax.numpy as jnp

    from .hybrid_block import observations

    s = result.day_end_state.fields_by_component[SLOW]
    return jnp.concatenate((observations(result), jnp.stack([jnp.sum(s[k][0, 13]) for k in CARBON])))


def audit(x, initial):
    import numpy as np

    a = np.asarray(x)
    verify(a.ndim == 2 and a.shape[1] == len(FIELDS) and len(a) and np.isfinite(a).all(), "daily shape or values")
    data = dict(zip(FIELDS, a.T, strict=True))
    previous = np.r_[initial, data["biomass"][:-1]]
    residual = (
        data["biomass"] - previous - data["co2_to_bm"] + data["bm_to_litter"] + data["turnover_daily"] - data["NPP"]
    )
    npp = data["GPP"] - data["resp_maint"] - data["resp_growth"] - data["NPP"]
    gaps = dict(npp_gC=float(abs(npp).max()), live_gC=float(abs(residual).max()))
    verify(np.isfinite(initial) and max(gaps.values()) < 1e-8, ("carbon", gaps))
    return dict(
        closure=gaps,
        sums={k: float(data[k].sum()) for k in ("GPP", "NPP", "resp_maint", "resp_growth")},
        endpoint={k: float(data[k][-1]) for k in ("AGB", "BGB", "biomass")},
        gpp_zeros=int((data["GPP"] == 0).sum()),
    )


def read_start(folder, manifest, resume, contract):
    """A digest detects corruption. A pickle still requires a trusted source."""
    rec = manifest["start"]
    if resume is None:
        raw = checked(folder / "start.pkl", rec["checkpoint_sha256"])
        archive = pickle.loads(raw)
        verify(archive["landpoint_id"] == rec["site"] and archive["end_year"] == rec["year"] - 1, "restart")
        state, year, clock = archive["state"], rec["year"], rec["initial_clock"]
    else:
        prev = json.loads((resume / "year.json").read_bytes())
        verify(prev["contract"] == contract and prev["days"] == 365, "restart contract")
        year, clock = prev["year"] + 1, prev["last_clock"]
        verify(year > rec["year"] and clock == rec["initial_clock"] + (year - rec["year"]) * 365 * 48, "resume clock")
        raw = checked(resume / "final.pkl", prev["restart_sha256"])
        state = pickle.loads(raw)
        verify(digest_state(state) == prev["last_state"], "resume state")
    verify(
        int(state.tstep) == 365 * 48 - 1 and int(state.source_clock_runtime.last_applied_istp) == clock, "initial clock"
    )
    return state, year, clock, sha(raw)


def check_year(forcing, year, ppm):
    """Native end timestamps roll at midnight. The final forcing still belongs to this file.

    See orchestration._driver_source_clock_payload 3376–3395 and
    _validate_compiled_source_clock_series 3489–3536. These checks augment
    the ordinary full metadata admission performed by hybrid_block.admit.
    """
    import numpy as np

    c = forcing.source_clock
    midnight = np.asarray(c.local_tstep) == 365 * 48 - 1
    np.testing.assert_array_equal(c.year, year + midnight.astype(np.int32))
    for a, expected in ((c.month, 1), (c.day, 1), (c.second, 0)):
        verify(np.all(np.asarray(a)[midnight] == expected), "year-end timestamp")
    verify(np.all(np.asarray(forcing.ccanopy) == ppm), "annual CO2")


def source_year(root, context, year, clock):
    import numpy as np

    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.driver.domain import forcing_file_for_year, read_annual_co2

    cfg = d.load_case_config(context.config_path)
    path = forcing_file_for_year(cfg, year)
    verify(path.resolve() == (root / f"data/forcing/cruncep_twodeg_{year}.nc").resolve(), "forcing path")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    verify(d._source_clock_setup(context).forcing_year == year, "forcing year")
    first = d._paper_compiled_forcing_day(context, year=year, start_tstep=0, steps_per_stomate=48)
    ppm = float(read_annual_co2(context.config_path, year))
    np.testing.assert_array_equal(np.ravel(first.source_clock.istp), clock + 1 + np.arange(48))
    np.testing.assert_array_equal(np.ravel(first.source_clock.local_tstep), np.arange(48))
    check_year(first, year, ppm)
    met = {
        k: sha(np.ascontiguousarray(getattr(first, k)).tobytes())
        for k in (
            "zlev",
            "zlevuv",
            "temp_air",
            "qair",
            "pb",
            "u",
            "v",
            "lwdown",
            "swdown",
            "precip_rain",
            "precip_snow",
            "salinity",
            "tide_height",
            "ccanopy",
        )
    }
    return dict(forcing_path=str(path), forcing_sha256=digest, co2=ppm, first_forcing=met)


def section(data, state, offset, length):
    import jax

    def part(x):
        return x[offset : offset + length]

    return data._replace(
        state=state, numbers=part(data.numbers), met=part(data.met), forcing=jax.tree.map(part, data.forcing)
    )


def measured(fn, *args):
    wall, cpu = perf_counter(), process_time()
    result = fn(*args)
    return result, dict(wall_s=perf_counter() - wall, cpu_s=process_time() - cpu)


def later(cfg, context, first, year, parts, p, norm, info):
    import jax
    import numpy as np

    from jax_orchidee.driver import orchestration as d

    from .hybrid_block import admit, evaluator
    from .hybrid_check import build

    (data, options), info["admit"] = measured(admit, cfg, context, first, year, sum(parts))
    check_year(data.forcing, year, info["co2"])
    args, info["transfer"] = measured(lambda: jax.block_until_ready(jax.device_put((p, np.ones(4), norm, data))))
    p, q, norm, data = args
    forward = evaluator(cfg, options, readout=daily)
    runs, outputs = {}, []
    info.update(build={}, calls=[])
    initial_clock = info["initial_clock"]
    state, offset = data.state, 0
    for n in parts:
        block = section(data, state, offset, n)
        inputs = jax.block_until_ready((p, q, norm, block))
        if n not in runs:
            runs[n], info["build"][str(n)] = build(forward, inputs)
        (state, obs), timing = measured(runs[n], *inputs)
        offset += n
        verify(
            int(state.tstep) == (offset + 1) * 48 - 1
            and int(state.source_clock_runtime.last_applied_istp) == initial_clock + (offset + 1) * 48,
            "block endpoint",
        )
        timing.update(days=n, through=offset + 1)
        info["calls"].append(timing)
        outputs.extend(np.asarray(obs))
        print(year, offset + 1, "through", timing, flush=True)
    return d.previous_packet_from_fast_state(state), outputs


def simulate(args, folder, state, manifest, year, days, clock, deck, parts, p, norm, contract, predecessor):
    import jax

    from jax_orchidee.driver import orchestration as d

    from .coupled_horizon_adapter import installed

    start, cpu = perf_counter(), process_time()
    verify(not d.driver_year_handoff_state_gaps(state), "missing native restart fields")
    folder.mkdir(exist_ok=False)
    receipt = dict(manifest["start"], year=year)
    (cfg, ctx, checks), preparation = measured(prepare, args.root, folder, receipt, deck, args.vcmax_scale)
    info = dict(
        contract=contract,
        year=year,
        days=days,
        initial_clock=clock,
        previous_sha256=predecessor,
        start_state=digest_state(state),
        prepare=preparation,
        **checks,
    )

    def native_step(config, context, packet, index):
        result = transition(config, context, packet, year, index)
        verify(result.ready_for_day_end_state, ("native day", year, index))
        jax.block_until_ready(result.day_end_state.fields_by_component)
        return result

    rows = []
    with installed(p, norm):
        for day in range(1, 2 if parts else days + 1):
            result, timing = measured(native_step, cfg, ctx, state, day)
            row = row_for(day, result, state)
            verify(row["clock"] == clock + 48 * day, "day clock")
            state = result.day_end_state
            rows.append([row[k] for k in FIELDS])
            if day == 1:
                ctx = result.prepared_context
                info.update(first_day=timing, first_state=row["state_sha256"], previous_carbon=row["previous_carbon"])
                info.update(source_year(args.root, ctx, year, clock))
                if year == manifest["start"]["year"]:
                    verify(info["forcing_sha256"] == manifest["start"]["forcing_sha256"], "first forcing")
                print("native start", year, info["co2"], row["GPP"], timing, flush=True)
            else:
                info.setdefault("native", []).append(timing)
    if parts:
        state, extra = later(cfg, ctx, state, year, parts, p, norm, info)
        rows.extend(extra)
    verify(len(rows) == days and int(state.tstep) == days * 48 - 1, "local end")
    last = int(state.source_clock_runtime.last_applied_istp)
    verify(last == clock + 48 * days, "global end")
    verify(not d.driver_year_handoff_state_gaps(state), "incomplete packet")
    info.update(audit(rows, info["previous_carbon"]))
    ledger = folder / "days.jsonl"
    with ledger.open("x", encoding="utf8") as log:
        for i, values in enumerate(rows, 1):
            record = dict(day=i, clock=clock + 48 * i, **dict(zip(FIELDS, map(float, values), strict=True)))
            print(json.dumps(record, allow_nan=False), file=log)
    blob = pickle.dumps(state, protocol=5)
    (folder / "final.pkl").write_bytes(blob)
    info.update(
        last_clock=last,
        last_state=digest_state(state),
        restart_sha256=sha(blob),
        daily_sha256=sha(ledger.read_bytes()),
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
    )
    write(folder / "year.json", info)
    print(year, days, info["sums"], info["endpoint"], info["closure"], flush=True)
    return state, info


def run(args):
    t0, c0 = perf_counter(), process_time()
    proc, ident = runtime(args)
    info = identity(args)
    verify(args.vcmax_scale > 0, "VCMAX scale")
    counts = schedule(args.days, args.block)
    raw = (args.bundle / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    verify(
        manifest["format"] == 1
        and manifest["package"] == ident["source_sha256"]
        and manifest["physics"] == info["physics"],
        "package identity",
    )
    checked(args.root / "configs/orchidee_man_250919.yaml", manifest["config"])
    deck = checked(args.bundle / "used_run.def", manifest["deck"])
    mode = manifest["mode"]
    verify(mode in ("control", "direct", "feedback"), "mode")
    if mode == "control":
        verify(manifest["name"] == "control" and "weights" not in manifest, "control")
        p = norm = None
    else:
        p, norm = restore_weights(
            args.bundle / "weights.npz", manifest["weights"], mode == "feedback", seed=manifest["seed"]
        )
    contract = dict(bundle=sha(raw), vcmax_scale=args.vcmax_scale, physics=info["physics"], scripts=scripts(SOURCES))
    state, year, clock, predecessor = read_start(args.bundle, manifest, args.resume, contract)
    args.output.mkdir(exist_ok=False, parents=True)
    info.update(
        contract=contract,
        manifest=manifest,
        years={},
        runtime=ident,
        block=args.block,
        environment={
            k: os.getenv(k)
            for k in ("PJRT_NPROC", "XLA_FLAGS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    )
    report = args.output / "run.json"
    write(report, info)
    for steps, parts in zip(args.days, counts, strict=True):
        folder = args.output / str(year)
        state, record = simulate(
            args, folder, state, manifest, year, steps, clock, deck, parts, p, norm, contract, predecessor
        )
        info["years"][str(year)] = sha((folder / "year.json").read_bytes())
        clock, predecessor = record["last_clock"], record["restart_sha256"]
        info.update(
            wall_s=perf_counter() - t0, cpu_s=process_time() - c0, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(report, info)
        year += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "bundle", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--days", nargs="+", type=int, default=[365])
    parser.add_argument("--block", type=int, default=28, help="days per compiled block, 0 for ordinary day driver")
    parser.add_argument("--resume", type=Path, help="trusted, completed prior year directory")
    parser.add_argument("--vcmax-scale", type=float, default=1.0)
    parser.add_argument("--cpu", type=int, default=6)
    run(parser.parse_args())
