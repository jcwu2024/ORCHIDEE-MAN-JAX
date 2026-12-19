"""Record hydrology stages at the normal paper driver boundary, without changing a state."""

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .delivery_capture import prepare, read_inputs, row_for, sha, transition, verify
from .delivery_observer import Observer
from .memory_inputs import runtime
from .threshold_capture import CHECKPOINT, SITE


def stage_fields(kw, thermal):
    """Single point, PFT14, soil tile 4. Keep the final and intermediate flows distinct."""
    import jax.numpy as jnp

    h = kw["hydrol"]
    m, a = h.module, h.module_inputs
    s = m.soil
    tile = s.tile_results[3]
    x, alt = tile.solve, s.evap_bare_limit_alt
    over = x.over_mcs_routing
    e, t = kw["enerbil_local"].step.flux, kw["thermosoil"].module

    def scalar(v):
        return jnp.asarray(v).reshape(())

    def component(v):
        return jnp.asarray(v)[0, 3]

    def potential(v):
        value = jnp.asarray(v)
        return scalar(value) if value.size == 1 else component(value)

    fields = dict(
        dz=jnp.asarray(a["dz_mm"]).reshape(11),
        zz=jnp.asarray(a["zz_mm"]).reshape(11),
        areas=a["soiltile"][0],
        mask=m.vegupd.mask_soiltile[0],
        frac_bare=component(m.vegupd.frac_bare_ns),
        free_drain=component(a["free_drain_coef"]),
        reinfiltration=component(a["reinfiltration_soil"]),
        irrigation=component(a["irrigation_soil"]),
        subsink=scalar(m.flood.subsinksoil),
        inlet_mc=a["mc"][0, :, 3],
        inlet_mcl=a["mcl"][0, :, 3],
        inlet_roots=h.diagnostic_inputs["nroot"][0, 13],
        inlet_us=a["us"][0, 13, 3],
        inlet_store=component(a["water2infilt"]),
        frozen=s.profil_froz_hydro_ns[0, :, 3],
        split_rain=component(m.split.precisol_ns),
        split_ae=component(m.split.ae_ns),
        sink=m.split.rootsink[0, :, 3],
        flux_top=scalar(tile.surface.flux_top),
        flux_infilt=scalar(tile.surface.flux_infilt),
        infilt_mc=tile.infilt.mc[0],
        accepted=scalar(tile.infilt.qinfilt),
        rejected=scalar(tile.infilt.ru_infilt),
        raw_mc=x.mc_after_mcl_update[0],
        raw_drain=scalar(x.dr_before_corr),
        correction=scalar(x.dr_corrnum),
        corrected_drain=scalar(x.dr_after_corr),
        over_mc=over.mc[0],
        over_drain=scalar(over.dr_corr_ns),
        over_runoff=scalar(over.ru_corr_ns),
        under=component(s.is_under_mcr),
        final_mc=s.mc[0, :, 3],
        final_store=component(s.water2infilt),
        runoff=component(s.ru_ns),
        drain=component(s.dr_ns),
        tmcint=component(s.tmcint_for_evap_bare_limit),
        tmc_dummy=component(alt.tmc),
        flux_bottom=component(alt.flux_bottom),
        evapot_penm=potential(a["evapot_corr"]),
        litter=component(h.diagnostics.tmc_litter),
    )
    if thermal:
        fields.update(
            netrad=scalar(e.netrad),
            sensible=scalar(e.fluxsens),
            latent=scalar(e.fluxlat),
            ptn=t.profile.ptn[0],
            stempdiag=t.profile.stempdiag[0],
            soilflx=scalar(t.coef.soilflx),
            soilcap=scalar(t.coef.soilcap),
            pcapa=t.getdiff.pcapa[0],
            pkappa=t.getdiff.pkappa[0],
            cgrnd=t.coef.soil.cgrnd[0],
            dgrnd=t.coef.soil.dgrnd[0],
        )
    for k in ("njsc", "dt_days", "vegtot", "mcs", "mcr", "peat_hydro", "doponds", "ok_freeze_cwrr", "reinf_slope"):
        fields[k] = scalar(a[k])
    for stage, coef in (("before", tile.coef_before_infilt), ("after", tile.coef_after_infilt)):
        for key in ("bin_i", "a", "b", "d", "k"):
            fields[f"{stage}_{key}"] = getattr(coef, key)[0]
    return fields


class Stages(Observer):
    """Extend the archived observer alongside its own, unchanged clock and flux checks."""

    def __init__(self, thermal):
        super().__init__(exchange=True)
        self.thermal = thermal

    @contextmanager
    def installed(self):
        import jax
        import numpy as np

        from jax_orchidee.driver import orchestration as driver

        self.extra = Observer()
        original_day = driver._paper_1961_later_day_half_hour_transition

        def observe_day(config, **kwargs):
            # Read the prepared atmospheric inputs outside XLA. Exposing u,v
            # inside the scan can perturb the last bit of wind speed and GPP.
            day = kwargs["day_inputs"]
            forcing = day.compiled_forcing_series
            result = original_day(config, **kwargs)
            self.weather = {}
            for name in ("u", "v", "lwdown", "precip_snow"):
                if forcing is None:
                    values = [getattr(driver._compiled_half_hour_forcing(i), name) for i in day.half_hour_inputs]
                else:
                    values = getattr(forcing, name)
                self.weather[name] = np.asarray(values).reshape(48)
            self.start = day.start
            return result

        with super().installed():
            original = driver._paper_next_step_runtime_entry_payload_from_components

            def observe(**kw):
                entry = original(**kw)
                if entry is not None:
                    jax.debug.callback(self.extra.record, kw["tstep"], stage_fields(kw, self.thermal), ordered=True)
                return entry

            driver._paper_next_step_runtime_entry_payload_from_components = observe
            driver._paper_1961_later_day_half_hour_transition = observe_day
            try:
                yield self
            finally:
                driver._paper_1961_later_day_half_hour_transition = original_day
                driver._paper_next_step_runtime_entry_payload_from_components = original

    def finish(self, day, clock, row):
        import numpy as np

        f = super().finish(day, clock, row)
        steps = range((day - 1) * 48, day * 48)
        verify(self.start == steps.start, "weather clock")
        f.update(self.weather)
        rows = self.extra.rows
        verify(sorted(rows) == list(steps), "stage clock")
        for k in rows[steps.start]:
            verify(k not in f, k)
            f[k] = np.stack([rows[i][k] for i in steps])
            verify(np.isfinite(f[k]).all(), k)
        rows.clear()
        return f


def inputs(root, site, ident):
    """Verify the same weather, deck and trusted restart as the uninstrumented delivery run."""
    base = root / "outputs/research/monthly_coarse_graining"
    if site == "109":
        path = base / "threshold_20261218"
        ref = path / "control"
        old = path / "recorded"
        info = json.loads((ref / "run.json").read_bytes())
        blob = (
            root / "outputs/e8-17080612/results" / SITE / "compiled_checkpoints/paper_driver_2001_year_end_state.pkl"
        ).read_bytes()
        verify(sha(blob) == CHECKPOINT == info["checkpoint"], "109 checkpoint")
        saved = pickle.loads(blob)
        state = saved["state"]
        verify(saved["landpoint_id"] == SITE and saved["end_year"] == 2001, "109 restart")
        with (root / "data/forcing/cruncep_twodeg_2002.nc").open("rb") as stream:
            verify(hashlib.file_digest(stream, "sha256").hexdigest() == info["forcing"], "109 forcing")
        receipt = dict(
            site=SITE,
            year=2002,
            parameter_readback=info["parameters"],
            initial_clock=718320,
            checkpoint_sha256=CHECKPOINT,
            forcing_sha256=info["forcing"],
        )
        deck = (ref / "used_run.def").read_bytes()
        ledger, key, record = "days.jsonl", "ledger", "frames_365.npz"
    else:
        ref = base / "delivery_20261217/control/359/100"
        old = base / "exchange_20261217/observed/359/100"
        info = json.loads((ref / "run.json").read_bytes())
        state, receipt, deck, _ = read_inputs(root, "359", ident)
        ledger, key, record = "daily.jsonl", "daily_sha256", "frames.npz"
    verify(int(state.source_clock_runtime.last_applied_istp) == receipt["initial_clock"], "start clock")
    for k in ("site", "year"):
        verify(info[k] == receipt[k], k)
    verify(sha(deck) == info["deck_sha256"] and info["runtime"]["source_sha256"] == ident["source_sha256"], "code/deck")
    rows = (ref / ledger).read_bytes()
    verify(sha(rows) == info[key], "control ledger")
    meta = json.loads((old / "run.json").read_bytes())
    expected = meta["frames"]["365"] if site == "109" else meta["frames_sha256"]
    verify(sha((old / record).read_bytes()) == expected, "old observations")
    provenance = dict(ledger=info[key], old_frames=expected, control=str(ref), observed=str(old))
    return state, receipt, deck, [json.loads(x) for x in rows.splitlines()], old / record, provenance


def run(args):
    start = time.perf_counter()
    proc, ident = runtime(args)
    import numpy as np

    import jax_orchidee

    full_year = getattr(args, "full_year", False)
    verify(not full_year or args.site == "109", "only 109 has the archived full-year controls")
    state, receipt, deck, rows, previous, provenance = inputs(args.root, args.site, ident)
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    cfg, ctx, checks = prepare(args.root, dest, receipt, deck, 1.0)
    end = 365 if full_year else (101 if args.site == "109" else 7)
    verify(len(rows) >= end, "incomplete control ledger")
    report = dict(
        command=sys.argv,
        runtime=ident,
        python=sys.executable,
        module=jax_orchidee.__file__,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        physics=subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip(),
        script=sha(Path(__file__).read_bytes()),
        cpu=args.cpu,
        **provenance,
        **checks,
        **{k: receipt[k] for k in ("year", "site", "checkpoint_sha256", "forcing_sha256", "initial_clock")},
    )
    observer = Stages(args.thermal)
    frames = []
    print("started", report["site"], time.process_time(), flush=True)
    with np.load(previous, allow_pickle=False) as z:
        archived = {k: z[k][:end] for k in z.files}
    differences = {}
    with observer.installed(), (dest / "days.jsonl").open("x", encoding="utf8") as log:
        for day in range(1, end + 1):
            result = transition(cfg, ctx, state, receipt["year"], day)
            verify(result.ready_for_day_end_state, day)
            if day == 1:
                ctx = result.prepared_context
            row = row_for(day, result, state)
            verify(row["clock"] == receipt["initial_clock"] + 48 * day, "source clock")
            data = observer.finish(day, row["clock"], row)
            # The daily outputs and end-state hash must remain identical.
            # Exposing additional intermediates can change last bits of a JIT
            # readout. Keep the full discrepancy list, including counts.
            for k, v in archived.items():
                old = v[day - 1]
                got = data[k]
                if not np.array_equal(got, old):
                    diff = np.abs(got - old)
                    record = differences.setdefault(k, dict(count=0, peak=0.0, relative=0.0))
                    record["count"] += int(np.count_nonzero(diff))
                    record["peak"] = max(record["peak"], float(diff.max()))
                    scale = np.where(old == 0, 1.0, np.abs(old))
                    record["relative"] = max(record["relative"], float((diff / scale).max()))
                    if day == 1:
                        print(k, record, flush=True)
                    verify(got.dtype.kind == "f", k)
            mismatch = {k: (v, rows[day - 1][k]) for k, v in row.items() if v != rows[day - 1][k]}
            if mismatch or any(v["relative"] > 2e-14 for v in differences.values()):
                failure = dict(**report, day=day, mismatches=mismatch, fields=differences, cpu_s=time.process_time())
                (dest / "mismatch.json").write_text(json.dumps(failure, indent=2), encoding="utf8")
                raise ValueError((day, mismatch, differences))
            for k in differences:
                np.testing.assert_allclose(data[k], archived[k][day - 1], rtol=2e-14, atol=0, err_msg=f"{day} {k}")
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            state = result.day_end_state
            frames.append(data)
            if day <= 2 or day == end or day % 20 == 0:
                print("verified", day, len(data), round(time.process_time(), 2), flush=True)
    target = dest / "stages.npz"
    np.savez_compressed(target, **{k: np.stack([f[k] for f in frames]) for k in frames[0]})
    report.update(
        days=end,
        fields=len(frames[0]),
        matched_fields=len(archived),
        readout_differences=differences,
        frames=sha(target.read_bytes()),
        daily=sha((dest / "days.jsonl").read_bytes()),
        cpu_s=time.process_time(),
        wall_s=time.perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (dest / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--site", choices=("109", "359"), required=True)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--thermal", action="store_true")
    parser.add_argument("--full-year", action="store_true", help="All 365 verified days at site 109")
    run(parser.parse_args())
