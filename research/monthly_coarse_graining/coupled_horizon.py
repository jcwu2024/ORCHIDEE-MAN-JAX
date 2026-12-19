"""One independent live driver trajectory using a frozen 13-channel decoder."""

import argparse
import hashlib
import json
import pickle
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from .delivery_capture import HANDOFF, NAMES, prepare, row_for, sha, transition, verify
from .delivery_observer import Observer
from .fit_water import scripts
from .memory_inputs import runtime

BASE = "outputs/research/monthly_coarse_graining"


def initial_inputs(root, site, identity):
    """Read only the trusted initial packet, ordinary forcing and parameter deck.

    These receipt checks use the original run's input identities. No teacher
    time series, labels, states after initialization, or targets are loaded.
    """
    from .threshold_capture import CHECKPOINT, SITE

    if site == "109":
        path = root / BASE / "threshold_20261218/control"
        info = json.loads((path / "run.json").read_bytes())
        checkpoint = (
            root / "outputs/e8-17080612/results" / SITE / "compiled_checkpoints/paper_driver_2001_year_end_state.pkl"
        )
        verify(info["checkpoint"] == CHECKPOINT, "checkpoint receipt")
        receipt = dict(
            site=SITE,
            year=2002,
            parameter_readback=info["parameters"],
            initial_clock=718320,
            checkpoint_sha256=CHECKPOINT,
            forcing_sha256=info["forcing"],
        )
    else:
        path = root / HANDOFF / "multisite/359/centre"
        info = json.loads((path / "result.json").read_bytes())
        receipt = {
            k: info[k]
            for k in ("site", "year", "parameter_readback", "initial_clock", "checkpoint_sha256", "forcing_sha256")
        }
        checkpoint = (
            root / "outputs/hy12/b2/natural/r/359.0-071.0/compiled_checkpoints/paper_driver_1962_year_end_state.pkl"
        )
    deck = (path / "used_run.def").read_bytes()
    verify(sha(deck) == info["deck_sha256"], "initial deck")
    verify(info["runtime"]["source_sha256"] == identity["source_sha256"], "physical delivery source")
    blob = checkpoint.read_bytes()
    verify(sha(blob) == receipt["checkpoint_sha256"], "initial packet")
    archived = pickle.loads(blob)
    verify(archived["landpoint_id"] == receipt["site"] and archived["end_year"] == receipt["year"] - 1, "restart")
    state = archived["state"]
    verify(int(state.source_clock_runtime.last_applied_istp) == receipt["initial_clock"], "initial clock")
    forcing = root / f"data/forcing/cruncep_twodeg_{receipt['year']}.nc"
    with forcing.open("rb") as stream:
        verify(hashlib.file_digest(stream, "sha256").hexdigest() == receipt["forcing_sha256"], "forcing")
    return state, receipt, deck, dict(restart=str(checkpoint), forcing=str(forcing), receipt=str(path))


def restore_weights(path, digest, feedback, *, seed=17, fresh=False):
    import jax
    import numpy as np

    from .fit_water import restore
    from .water_decoder import Scale, Scaling, init

    example = Scaling(
        Scale(np.zeros(13), np.ones(13)),
        Scale(np.zeros(34), np.ones(34)),
        Scale(np.zeros(24), np.ones(24)),
        np.ones(13),
    )
    if fresh:
        # Plumbing smoke only. Do not interpret this untrained checkpoint as a model.
        p, norm = init(seed, feedback), example._replace(channels=np.r_[1.0, np.full(11, 0.001), 0.01])
    else:
        verify(path is not None and digest is not None, "checkpoint path and SHA256 required")
        p, norm = restore(path, digest, seed, feedback, example)
    layout = jax.tree.leaves((init(seed, feedback), example))
    for expected, actual in zip(layout, jax.tree.leaves((p, norm)), strict=True):
        verify(expected.shape == actual.shape and np.isfinite(actual).all(), "weight shape or values")
    for s in (norm.weather, norm.state, norm.local):
        verify((s.divisor > 0).all(), "normalization divisor")
    verify((norm.channels > 0).all(), "channel scaling")
    return jax.device_put((p, norm))


class LiveObserver(Observer):
    """Actual propagated components, including the original energy and soil heat."""

    def __init__(self):
        super().__init__(exchange=True)
        self.extra = Observer()
        self.proposals = Observer()

    @contextmanager
    def installed(self):
        import jax
        import jax.numpy as jnp

        from jax_orchidee.driver import orchestration as driver

        from .coupled_horizon_adapter import day_weather, forcing_day

        original_day = driver._paper_1961_later_day_half_hour_transition

        def day(config, **kw):
            raw = forcing_day(kw["day_inputs"])
            self.met = day_weather(raw)
            self.start = kw["day_inputs"].start
            return original_day(config, **kw)

        with super().installed():
            original = driver._paper_next_step_runtime_entry_payload_from_components

            def capture(**kw):
                entry = original(**kw)
                if entry is not None:
                    h = kw["hydrol"]
                    a, d, m = h.module_inputs, h.diagnostic_inputs, h.module
                    s = m.soil
                    e, t = kw["enerbil_local"].step.flux, kw["thermosoil"].module

                    def scalar(x):
                        return jnp.asarray(x).reshape(())

                    f = dict(
                        dz=jnp.asarray(a["dz_mm"]).reshape(11),
                        zz=jnp.asarray(a["zz_mm"]).reshape(11),
                        inlet_mc=a["mc"][0, :, 3],
                        inlet_mcl=a["mcl"][0, :, 3],
                        inlet_roots=d["nroot"][0, 13],
                        inlet_us=a["us"][0, 13, 3],
                        inlet_store=a["water2infilt"][0, 3],
                        final_mc=s.mc[0, :, 3],
                        final_store=s.water2infilt[0, 3],
                        sink=m.split.rootsink[0, :, 3],
                        runoff=s.ru_ns[0, 3],
                        drain=s.dr_ns[0, 3],
                        under=s.is_under_mcr[0, 3],
                        virtual_live=(
                            s.tmcint_for_evap_bare_limit - s.evap_bare_limit_alt.tmc - s.evap_bare_limit_alt.flux_bottom
                        )[0, 3],
                        tmcint=s.tmcint_for_evap_bare_limit[0, 3],
                        frac_bare=m.vegupd.frac_bare_ns[0, 3],
                        area=a["soiltile"][0],
                        frozen=s.profil_froz_hydro_ns[0, :, 3],
                        netrad=scalar(e.netrad),
                        sensible=scalar(e.fluxsens),
                        latent=scalar(e.fluxlat),
                        ptn=t.profile.ptn[0],
                        stempdiag=t.profile.stempdiag[0],
                        soilflx=scalar(t.coef.soilflx),
                        soilcap=scalar(t.coef.soilcap),
                    )
                    jax.debug.callback(self.extra.record, kw["tstep"], f, ordered=True)
                return entry

            driver._paper_next_step_runtime_entry_payload_from_components = capture
            driver._paper_1961_later_day_half_hour_transition = day
            try:
                yield self
            finally:
                driver._paper_next_step_runtime_entry_payload_from_components = original
                driver._paper_1961_later_day_half_hour_transition = original_day

    def finish(self, day, clock, row):
        import numpy as np

        from .decoder_weather import weather

        f = super().finish(day, clock, row)
        steps = list(range((day - 1) * 48, day * 48))
        verify(self.start == steps[0] and sorted(self.extra.rows) == steps, "observation clock")
        for k in self.extra.rows[steps[0]]:
            f[k] = np.stack([self.extra.rows[i][k] for i in steps])
        self.extra.rows.clear()
        # Verify atmospheric features read from the original payload against
        # live C3/energy readouts, which consume those same values.
        for column, name, scale in ((3, "v", 1), (4, "u", 1), (6, "lwdown", 1), (8, "precip_snow", 1800)):
            f[name] = self.met[:, column] * scale
        np.testing.assert_array_equal(
            self.met,
            weather(
                {
                    k: f[k][None]
                    for k in ("istp", "t2m", "pb", "qair", "v", "u", "swdown", "lwdown", "rain", "precip_snow")
                }
            )[0],
        )
        f["weather"] = self.met
        if self.proposals.rows:
            verify(sorted(self.proposals.rows) == steps, "proposal clock")
            for k in self.proposals.rows[steps[0]]:
                f[k] = np.stack([self.proposals.rows[i][k] for i in steps])
            self.proposals.rows.clear()
            for a, b in (
                ("expected_roots", "roots"),
                ("expected_us", "uptake"),
                ("expected_limit", "limit_out"),
                ("virtual_budget", "virtual_live"),
                ("actual_sink", "sink"),
            ):
                np.testing.assert_allclose(f[a], f[b], atol=1e-9, rtol=0, err_msg=a)
        for k, v in f.items():
            verify(np.isfinite(v).all(), k)
        return f


def validate(f, rows):
    import numpy as np

    from .coupled_trial import closure
    from .water_ledger import weights

    out = closure(f, rows)

    def maximum(x):
        return float(np.max(np.abs(x)))

    dz = f["dz"][0, 0]
    w = np.asarray(weights(dz))
    for before, after in (
        ("inlet_mc", "final_mc"),
        ("inlet_roots", "roots"),
        ("inlet_us", "uptake"),
        ("limit", "limit_out"),
        ("humrel", "end_humrel"),
    ):
        a, b = (f[k].reshape(-1, *f[k].shape[2:]) for k in (before, after))
        out[before + "_lag"] = maximum(a[1:] - b[:-1])
    out.update(
        soil_mm=maximum(
            (f["final_mc"] - f["inlet_mc"]) @ w - f["ground"] + f["bare"] + f["sink"].sum(-1) + f["runoff"] + f["drain"]
        ),
        actual_root_sink=maximum(f["sink"].sum(-1) - np.where(f["humrel"] > 1e-8, f["transpir"], 0)),
        moisture_storage=maximum(f["final_mc"] @ w - f["tmcint"]),
    )
    verify(max(out.values()) < 1e-8, out)
    if "proposal" in f:
        verify(f["feasible"].all() and maximum(f["balance"]) < 1e-8, "ledger")
        out["ledger_mm"] = maximum(f["balance"])
        out["virtual_mm"] = maximum(f["virtual_budget"] - f["virtual_live"])
    return out


def zero_check(root, site, rows):
    # Post-run comparison only. The actual driver never receives these rows.
    base = root / BASE / ("threshold_20261218/control" if site == "109" else "delivery_20261217/control/359/100")
    meta = json.loads((base / "run.json").read_bytes())
    raw = (base / ("days.jsonl" if site == "109" else "daily.jsonl")).read_bytes()
    verify(sha(raw) == meta["ledger" if site == "109" else "daily_sha256"], "reference daily digest")
    ref = [json.loads(r) for r in raw.splitlines()]
    matched = min(len(ref), len(rows))
    verify(all(a == b for a, b in zip(rows[:matched], ref[:matched], strict=True)), "zero-match")
    return dict(archive=str(base), days=matched, daily_sha256=sha(raw))


def read_run(path):
    import numpy as np

    meta = json.loads((path / "run.json").read_bytes())
    raw = (path / "days.jsonl").read_bytes()
    frames = path / "coupled.npz"
    verify(meta["daily"] == sha(raw) and meta["frames"] == sha(frames.read_bytes()), "run files")
    verify(meta["deck_sha256"] == sha((path / "used_run.def").read_bytes()), "run deck")
    with np.load(frames, allow_pickle=False) as z:
        data = dict(z)
    return meta, data, [json.loads(x) for x in raw.splitlines()]


def compare(reference, alternative):
    """Compare two independent completed runs on their common source clock."""
    import numpy as np

    from .coupled_metrics import summarize
    from .coupled_trial import carbon_branches, totals

    a, x, xr = read_run(reference)
    b, y, yr = read_run(alternative)
    for name in ("physics", "site", "year", "checkpoint_sha256", "forcing_sha256", "initial_clock", "days"):
        verify(a[name] == b[name], "pair provenance " + name)
    # For a rain intervention, only the explicitly changed rain column may
    # differ. Other meteorology, clock and forcing identity remain exact.
    np.testing.assert_array_equal(x["weather"][..., np.r_[:7, 8:13]], y["weather"][..., np.r_[:7, 8:13]])
    if a["rain"] == b["rain"]:
        np.testing.assert_array_equal(x["weather"], y["weather"])
    out = summarize(x, y)
    out.update(
        reference=totals(xr),
        alternative=totals(yr),
        carbon_branches=carbon_branches(xr, yr),
        closure=dict(reference=validate(x, xr), alternative=validate(y, yr)),
        soil_temperature_rmse=float(np.sqrt(np.mean((x["ptn"] - y["ptn"]) ** 2))),
        low_water_steps=[int(z["under"].sum()) for z in (x, y)],
    )
    # Inputs to each day are inherited and differences can accumulate. Keep
    # each actual daily stock and flux available in the paired report.
    out["daily_response"] = [{k: q[k] - r[k] for k in NAMES} | {"day": r["day"]} for r, q in zip(xr, yr, strict=True)]
    return out


def trajectory(args, state, receipt, provenance, cfg, ctx, checks, proc, identity, observer, adapter):
    import numpy as np

    import jax_orchidee

    started, cpu_started = time.perf_counter(), time.process_time()
    dest = args.output
    report = dict(
        command=sys.argv,
        runtime=identity,
        python=sys.executable,
        module=jax_orchidee.__file__,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        physics=subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip(),
        scripts=scripts(
            [
                "coupled_horizon",
                "coupled_horizon_adapter",
                "water_decoder",
                "water_ledger",
                "decoder_weather",
                "delivery_capture",
                "delivery_observer",
                "coupled_trial",
            ]
        ),
        cpu=args.cpu,
        mode=args.mode,
        weights=str(args.weights) if args.weights else None,
        weights_sha=args.weights_sha,
        fresh=args.fresh,
        seed=args.seed,
        vcmax_scale=args.vcmax_scale,
        rain=[args.rain_scale, args.rain_start, args.rain_days],
        jit_before=adapter.stats(),
        **provenance,
        **checks,
        **{k: receipt[k] for k in ("year", "site", "checkpoint_sha256", "forcing_sha256", "initial_clock")},
    )
    rows, frames, seconds = [], [], []
    print("started", args.site, args.mode, args.vcmax_scale, args.days, flush=True)
    with (dest / "days.jsonl").open("x", encoding="utf8") as log:
        for d in range(1, args.days + 1):
            tick, c0 = time.perf_counter(), time.process_time()
            result = transition(cfg, ctx, state, receipt["year"], d)
            verify(result.ready_for_day_end_state, d)
            if d == 1:
                ctx = result.prepared_context
            row = row_for(d, result, state)
            verify(row["clock"] == receipt["initial_clock"] + 48 * d, "source clock")
            frame = observer.finish(d, row["clock"], row)
            # The 109 threshold archive also records the end-of-day active
            # root set. Compare the entire row, including this extra field.
            if args.site == "109":
                support = frame["roots"][-1] > 0
                row["mask"] = int(support @ (2 ** np.arange(11)))
            frames.append(frame)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            state = result.day_end_state
            seconds.append((time.perf_counter() - tick, time.process_time() - c0))
            print(args.site, args.mode, d, row["GPP"], round(time.process_time(), 2), flush=True)
            verify(proc.memory_info().peak_wset < 10 * 2**30, "resident cap")
    f = {k: np.stack([x[k] for x in frames]) for k in frames[0]}
    report["closure"] = validate(f, rows)
    if args.mode == "control" and args.vcmax_scale == 1 and args.rain_scale == 1:
        report["zero_change"] = zero_check(args.root, args.site, rows)
    target = dest / "coupled.npz"
    np.savez_compressed(target, **f)
    report.update(
        days=len(rows),
        frames=sha(target.read_bytes()),
        daily=sha((dest / "days.jsonl").read_bytes()),
        day_seconds=seconds,
        wall_s=time.perf_counter() - started,
        cpu_s=time.process_time() - cpu_started,
        cumulative_cpu_s=time.process_time(),
        jit_after=adapter.stats(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        under_steps=int(f["under"].sum()),
        saturation_steps=int((f["saturation"] > 0).sum()) if "saturation" in f else None,
    )
    (dest / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    return report


def get_weights(args):
    return (
        (None, None)
        if args.mode == "control"
        else restore_weights(args.weights, args.weights_sha, args.mode == "feedback", seed=args.seed, fresh=args.fresh)
    )


def run_batch(args, proc, identity, state, receipt, deck, provenance):
    """Repeat trajectories from one immutable input packet and compiled context."""
    import jax

    from .coupled_horizon_adapter import installed

    verify(args.mode != "control", "batch expects one learned architecture")
    source = args.batch_plan.resolve()
    plan_blob = source.read_bytes()
    plan = json.loads(plan_blob)
    trials = plan["trials"] if isinstance(plan, dict) else plan
    names = [trial["name"] for trial in trials]
    verify(names and len(names) == len(set(names)), "unique trial names required")
    verify(all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", x) for x in names), "invalid trial name")
    batch = args.output / "batch.json"
    contract = dict(
        plan_sha256=sha(plan_blob),
        site=args.site,
        days=args.days,
        mode=args.mode,
        vcmax_scale=args.vcmax_scale,
        rain=[args.rain_scale, args.rain_start, args.rain_days],
        checkpoint_sha256=receipt["checkpoint_sha256"],
        forcing_sha256=receipt["forcing_sha256"],
        deck_sha256=sha(deck),
        source_sha256=identity["source_sha256"],
    )
    if args.resume_batch:
        report = json.loads(batch.read_bytes())
        verify(report["contract"] == contract, "resume batch specification differs")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        report = dict(contract=contract, plan=str(source), trials={})
    cfg, ctx, checks = prepare(args.root, args.output, receipt, deck, args.vcmax_scale)
    batch.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    initial = pickle.dumps(state, protocol=5)
    observer = LiveObserver()

    def options(trial):
        path = trial.get("weights")
        return SimpleNamespace(
            **{
                **vars(args),
                "seed": trial.get("seed", args.seed),
                "fresh": trial.get("fresh", args.fresh),
                "weights": None if path is None else source.parent / path,
                "weights_sha": trial.get("weights_sha"),
            }
        )

    first = options(trials[0])
    p, norm = get_weights(first)
    with observer.installed(), installed(p, norm, record=observer.proposals.record) as adapter:
        for trial in trials:
            name = trial["name"]
            opt = options(trial)
            entry = report["trials"].get(name, {})
            if entry.get("status") == "complete":
                path = args.output / entry["directory"]
                verify(entry["manifest"] == sha((path / "run.json").read_bytes()), "completed trial manifest")
                found, _, _ = read_run(path)
                verify(
                    found["weights_sha"] == opt.weights_sha
                    and found["fresh"] == opt.fresh
                    and found["seed"] == opt.seed,
                    "completed trial identity",
                )
                continue
            directory = args.output / name
            attempt = 1
            while directory.exists():
                directory = args.output / f"{name}-retry-{attempt}"
                attempt += 1
            opt.output = directory
            p, norm = get_weights(opt)
            adapter.configure(p, norm, opt.rain_scale, opt.rain_start, opt.rain_days)
            directory.mkdir()
            (directory / "used_run.def").write_bytes((args.output / "used_run.def").read_bytes())
            try:
                result = trajectory(
                    opt, pickle.loads(initial), receipt, provenance, cfg, ctx, checks, proc, identity, observer, adapter
                )
                entry = dict(
                    status="complete",
                    directory=directory.name,
                    manifest=sha((directory / "run.json").read_bytes()),
                    wall_s=result["wall_s"],
                    cpu_s=result["cpu_s"],
                    peak_mib=result["peak_mib"],
                    jit_before=result["jit_before"],
                    jit_after=result["jit_after"],
                )
            except Exception as exc:
                # Model-domain and numerical failures are recorded and the
                # next checkpoint starts again from the same initial packet.
                # Other driver/programming and resource failures stop the batch.
                entry = dict(status="failed", directory=directory.name, error=repr(exc), jit_after=adapter.stats())
                report["trials"][name] = entry
                batch.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
                jax.effects_barrier()
                for recorder in (observer, observer.extra, observer.proposals):
                    recorder.rows.clear()
                if not ("coupled horizon domain" in str(exc) or "infeasible coupled ledger" in str(exc)):
                    raise
            report["trials"][name] = entry
            batch.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


def run(args):
    proc, identity = runtime(args)
    from .coupled_horizon_adapter import installed

    verify(1 <= args.days <= 365 and args.vcmax_scale > 0 and args.rain_scale >= 0, "run inputs")
    verify(1 <= args.rain_start <= 365 and 1 <= args.rain_days <= 365, "rain window")
    state, receipt, deck, provenance = initial_inputs(args.root, args.site, identity)
    if args.batch_plan is not None:
        return run_batch(args, proc, identity, state, receipt, deck, provenance)
    verify(not args.resume_batch, "resume-batch requires batch-plan")
    p, norm = get_weights(args)
    args.output.mkdir(parents=True, exist_ok=False)
    cfg, ctx, checks = prepare(args.root, args.output, receipt, deck, args.vcmax_scale)
    observer = LiveObserver()
    with (
        observer.installed(),
        installed(
            p,
            norm,
            rain_scale=args.rain_scale,
            rain_start=args.rain_start,
            rain_days=args.rain_days,
            record=observer.proposals.record,
        ) as adapter,
    ):
        return trajectory(args, state, receipt, provenance, cfg, ctx, checks, proc, identity, observer, adapter)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--site", choices=("109", "359"), required=True)
    p.add_argument("--days", type=int, required=True)
    p.add_argument("--cpu", type=int, default=12)
    p.add_argument("--mode", choices=("control", "direct", "feedback"), required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--weights-sha")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--fresh", action="store_true", help="Untrained smoke check only")
    p.add_argument("--vcmax-scale", type=float, default=1.0)
    p.add_argument("--rain-scale", type=float, default=1.0)
    p.add_argument("--rain-start", type=int, default=1)
    p.add_argument("--rain-days", type=int, default=1)
    p.add_argument("--batch-plan", type=Path, help="JSON checkpoints with common site, architecture and forcing")
    p.add_argument("--resume-batch", action="store_true", help="Skip verified complete trials and retry failed trials")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
