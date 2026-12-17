"""Short, isolated PFT14 runs using the ordinary delivery driver and archived restarts."""

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import tarfile
import time
from pathlib import Path

from .paired_cost import pin

HANDOFF = "outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff"
NAMES = ("GPP", "NPP", "AGB", "BGB")
DAYS = {"109": 95, "359": 7}
SLOW = "slowproc_stomate_previous_step_state"


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def digest_state(state):
    import jax
    import numpy as np

    h = hashlib.sha256()
    for path, v in jax.tree_util.tree_flatten_with_path(state.fields_by_component)[0]:
        a = np.asarray(v)
        # The accepted states have NaN in the PFT1 roughness slot only.
        if jax.tree_util.keystr(path) in (
            "['diffuco_previous_step_state']['roughheight_pft']",
            "['sechiba_finalize_state']['roughheight_pft']",
        ):
            verify(a.shape == (1, 14) and np.isnan(a[0, 0]) and np.isfinite(a[:, 1:]).all(), path)
        else:
            verify(a.dtype.kind in "fiub" and np.isfinite(a).all(), path)
        h.update(str((jax.tree_util.keystr(path), a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read_inputs(root, site, ident):
    import numpy as np

    folder = root / HANDOFF / "multisite" / site / "centre"
    receipt = json.loads((folder / "result.json").read_bytes())
    deck = (folder / "used_run.def").read_bytes()
    verify(sha(deck) == receipt["deck_sha256"], "deck")
    verify(
        ident["source_sha256"] == receipt["runtime"]["source_sha256"]
        and ident["packages"]["jax"] == receipt["runtime"]["packages"]["jax"],
        "delivery source",
    )
    if site == "109":
        path = root / "outputs/reviews/main-physics-20261201/first-eight-forward-execution/sample-109-1961.tar.gz"
        with tarfile.open(path, "r:gz") as tf:
            blob = tf.extractfile(
                "results/109.0-103.0/compiled_checkpoints/paper_driver_1961_year_end_state.pkl"
            ).read()
    else:
        path = root / "outputs/hy12/b2/natural/r/359.0-071.0/compiled_checkpoints/paper_driver_1962_year_end_state.pkl"
        blob = path.read_bytes()
    verify(sha(blob) == receipt["checkpoint_sha256"], "predecessor")
    saved = pickle.loads(blob)
    state = saved["state"]
    year = receipt["year"]
    verify(saved["landpoint_id"] == receipt["site"] and saved["end_year"] == year - 1, "station and year")
    verify(
        int(state.source_clock_runtime.last_applied_istp) == receipt["initial_clock"] and int(state.tstep) == 17519,
        "clock",
    )
    forcing = root / f"data/forcing/cruncep_twodeg_{year}.nc"
    with forcing.open("rb") as f:
        verify(hashlib.file_digest(f, "sha256").hexdigest() == receipt["forcing_sha256"], "weather")
    original = (folder / "states.pkl").read_bytes()
    verify(sha(original) == receipt["states_sha256"], "two-day reference")
    saved_states = pickle.loads(original)["states"]
    np.testing.assert_equal(len(saved_states), 3)
    return state, receipt, deck, saved_states


def prepare(root, output, receipt, deck, scale):
    import numpy as np

    from jax_orchidee.driver import orchestration as driver
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

    config = root / "configs/orchidee_man_250919.yaml"
    used = output / "used_run.def"
    expected = np.array(receipt["parameter_readback"])
    expected[0] *= scale
    if scale != 1:
        text, n = re.subn(
            r"(?mi)^[ \t]*VCMAX25__00014[ \t]*=[^\r\n]*", f"VCMAX25__00014 = {expected[0]:.17g}", deck.decode()
        )
        verify(n == 1, "VCMAX25")
        deck = text.encode()
    used.write_bytes(deck)
    ctx = driver.prepare_paper_1961_driver_context(
        config,
        year=receipt["year"],
        used_run_def_path=used,
        reference_run_dir=resolve_paper_landpoint_reference(root, receipt["site"]).output_dir,
    )
    params = driver._compiled_stomate_parameter_values(ctx)
    actual = [params.vcmax25[13], params.maint_resp_slope[13, 0], params.alloc_min[13], params.residence_time[13]]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    return (
        config,
        ctx,
        dict(deck_sha256=sha(deck), parameters=expected.tolist(), arjv=float(ctx.run_def_values["ARJV__00014"])),
    )


def transition(config, context, state, year, day):
    from jax_orchidee.driver import orchestration as driver

    options = dict(prepared_context=context, use_static_jit_daily_carbon=True, use_compiled_sechiba_day=True)
    if day == 1:
        return driver.paper_1961_driver_restart_year_start_day_result(
            config, previous_year_end_state=state, year=year, **options
        )
    return driver.paper_1961_driver_later_day_runtime_result(
        config, previous_state=state, year=year, day_index=day, start_tstep=(day - 1) * 48, **options
    )


def row_for(day, result, old):
    import numpy as np

    state = result.day_end_state
    s = state.fields_by_component[SLOW]
    o = result.daily_modelout.modelout
    values = {k: float(getattr(o, k + "_model")[0, 13]) for k in NAMES}
    fields = {
        k: float(np.asarray(s[k])[0, 13].sum())
        for k in (
            "biomass",
            "co2_to_bm",
            "bm_to_litter",
            "turnover_daily",
            "resp_maint",
            "resp_growth",
            "npp_daily",
            "gpp_daily",
        )
    }
    fields["previous_carbon"] = float(np.asarray(old.fields_by_component[SLOW]["biomass"])[0, 13].sum())
    return dict(
        day=day,
        clock=int(state.source_clock_runtime.last_applied_istp),
        **values,
        **fields,
        state_sha256=digest_state(state),
    )


def run(args):
    start = time.perf_counter()
    proc = pin(args.cpu)
    os.environ.update(ORCHIDEE_REPO_ROOT=str(args.root), JAX_COMPILATION_CACHE_DIR=str(args.cache.resolve()))
    args.cache.mkdir(exist_ok=True, parents=True)
    from contextlib import nullcontext

    from .delivery_observer import Observer

    observer = Observer(exchange=args.exchange) if args.observe or args.exchange else None
    with observer.installed() if observer else nullcontext():
        integrate(args, observer, start, proc)


def integrate(args, observer, start, proc):
    import jax
    import numpy as np

    from jax_orchidee.runners.run_identity import runtime_identity

    ident = runtime_identity()
    verify(ident["backend"] == "cpu" and ident["x64"] and proc.cpu_affinity() == [args.cpu], "CPU")
    for site in args.sites:
        state0, receipt, deck, reference = read_inputs(args.root, site, ident)
        for pct in args.scales:
            tic = time.perf_counter()
            dest = args.output / site / str(pct)
            dest.mkdir(parents=True, exist_ok=False)
            config, ctx, checks = prepare(args.root, dest, receipt, deck, pct / 100)
            days = DAYS[site]
            history = []
            frames = []
            state = state0
            print("start", site, pct, checks, flush=True)
            with (dest / "daily.jsonl").open("x", encoding="utf8") as log:
                for day in range(1, days + 1):
                    result = transition(config, ctx, state, receipt["year"], day)
                    verify(result.ready_for_day_end_state, "missing end state")
                    if day == 1:
                        ctx = result.prepared_context
                    new = result.day_end_state
                    jax.block_until_ready(new.fields_by_component)
                    row = row_for(day, result, state)
                    if observer:
                        frames.append(observer.finish(day, row["clock"], row))
                    verify(row["clock"] == receipt["initial_clock"] + 48 * day, "step")
                    if pct == 100 and day <= 2:
                        np.testing.assert_allclose(
                            [row[k] for k in NAMES],
                            [receipt["days"][day - 1]["values"][k] for k in NAMES],
                            rtol=0,
                            atol=2e-9,
                        )
                        verify(row["state_sha256"] == digest_state(reference[day]), "delivery state")
                    history.append(row)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    if day in (1, 2, days) or day % 10 == 0:
                        print(
                            site,
                            pct,
                            day,
                            round(row["GPP"], 6),
                            round(time.perf_counter() - tic, 1),
                            round(time.process_time(), 2),
                            flush=True,
                        )
                    state = new
            if observer:
                np.savez_compressed(dest / "frames.npz", **{k: np.stack([x[k] for x in frames]) for k in frames[0]})
            meta = dict(
                frames_sha256=sha((dest / "frames.npz").read_bytes()) if observer else None,
                observer_sha256=sha(Path(__file__).with_name("delivery_observer.py").read_bytes())
                if observer
                else None,
                site=receipt["site"],
                year=receipt["year"],
                initial_clock=receipt["initial_clock"],
                checkpoint_sha256=receipt["checkpoint_sha256"],
                forcing_sha256=receipt["forcing_sha256"],
                **checks,
                days=len(history),
                runtime=ident,
                python=sys.executable,
                command=sys.argv,
                cpu=args.cpu,
                source=sha(Path(__file__).read_bytes()),
                daily_sha256=sha((dest / "daily.jsonl").read_bytes()),
                seconds=time.perf_counter() - tic,
                cumulative_cpu_s=time.process_time(),
                total_s=time.perf_counter() - start,
                peak_mib=proc.memory_info().peak_wset / 2**20,
            )
            (dest / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sites", nargs="+", choices=list(DAYS), default=list(DAYS))
    parser.add_argument("--scales", type=int, nargs="+", choices=[100, 110, 90], default=[100])
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--observe", action="store_true")
    parser.add_argument("--exchange", action="store_true", help="also record canopy and soil water fluxes")
    run(parser.parse_args())
