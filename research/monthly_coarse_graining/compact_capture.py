"""Trace actual inputs/outputs of four half-hour modules using the native driver.

Only for validation. No state is returned to a model from these records.
The daily restart hashes and all 116 previously archived variables are
compared with the earlier control from the same initial state.
"""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, process_time

from .coupled_horizon import initial_inputs
from .delivery_capture import SLOW, prepare, row_for, sha, transition, verify
from .delivery_observer import Observer
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .stage_capture import Stages

ENERGY = (
    "temp_sol temp_sol_pft lwdown swnet pb emis epot_air petAcoef petBcoef qair peqAcoef peqBcoef "
    "soilflx soilflx_pft rau q_cdrag q_cdrag_pft vbeta vbeta_pft valpha vbeta1 vbeta2 vbeta3 "
    "vbeta3pot vbeta4 vbeta4_pft vbeta5 soilcap soilcap_pft veget_max"
).split()


def energy_fields(precall, kw, step):
    out = {k: precall.payload[k] for k in ENERGY}
    out.update({k: kw[k] for k in ("ok_laidev", "dt_sechiba", "ok_explicitsnow", "min_wind")})
    for k in ("precip_rain", "snowdz", "temp_air"):
        if precall.payload.get(k) is not None:
            out[k] = precall.payload[k]
    for group in ("surftemp", "flux", "evapveg_pft", "evapveg_grid", "evapot_corr"):
        obj = getattr(step, group)
        for k in obj._fields:
            if k != "provenance":
                out[f"out_{group}_{k}"] = getattr(obj, k)
    return out


def exchange_fields(kw):
    import jax.numpy as jnp

    from jax_orchidee.driver import orchestration as d

    def scalar(value):
        return jnp.asarray(value).reshape(())

    diff = kw["diffuco_local"]
    a, b = diff.kwargs, diff.result.boundary
    chain = b.process_chain
    tr, comb = chain.trans_co2, chain.closure.comb
    names = "zlev z0m z0h roughheight temp_sol temp_air qsurf qair pb rau tot_bare_soil evap_bare_lim snow flood_frac totfrac_nobio"
    out = {k: scalar(a[k]) for k in names.split()}
    for k in ("humrel", "veget", "veget_max", "lai", "qsintveg", "qsintmax", "rstruct"):
        name = k + "_in" if k in ("humrel", "rstruct") else k
        out[name] = a[k][0, 13]
    for k in ("swdown", "temp_growth", "ca", "vcmax", "arjv", "control_salinity", "control_inudate"):
        out[k] = scalar(a["trans_co2_inputs"][k])
    out.update(
        q_cdrag=scalar(b.drag.q_cdrag),
        q_cdrag_pft=b.drag.q_cdrag_pft[0, 13],
        raero=scalar(b.drag.raero),
        qsatt_surface=scalar(b.qsatt),
        vbeta23=chain.inter.vbeta23[0, 13],
        vbeta3pot=chain.closure.vbeta3pot[0, 13],
        vbeta5=scalar(chain.flood.vbeta5),
        leaf_ci=tr.canopy.leaf_ci[0],
        assimilate=scalar(tr.activity.assimilate),
        wind_z0=scalar(d._driver_wind_z0_from_previous_state(kw["previous_state"])),
    )
    for k in ("valpha", "vbeta", "vbeta1", "vbeta4"):
        out[k] = scalar(getattr(comb, k))
    for k in ("vbeta_pft", "vbeta2", "vbeta3", "vbeta4_pft", "humrel"):
        out[k] = getattr(comb, k)[0, 13]
    for k in ("gpp", "rstruct", "rveget", "gsmean", "cimean", "gstot_m_per_s", "gstop_m_per_s", "cresist"):
        out[k] = scalar(getattr(tr.output, k))
    return out


def heat_fields(kw):
    import jax.numpy as jnp

    from jax_orchidee.driver import orchestration as d

    h = kw["hydrol"]
    t = kw["thermosoil"].module
    m = h.thermosoil_moisture
    out = {k: getattr(m, k) for k in m._fields if k != "provenance"}
    out.update(
        temp_sol_new=kw["enerbil_local"].payload["temp_sol_new"],
        pcapa_en=t.getdiff.pcapa_en,
        shum_ngrnd_permalong=t.final.deephum_prof,
    )
    for src, keys in [
        (h.snow_state, "snowrho snowtemp snowdz snow"),
        (t.coef, "cgrnd_snow dgrnd_snow lambda_snow"),
        (t.energy, "temp_sol_beg surfheat_incr coldcont_incr ptn_beg"),
        (t.coef.soil, "soilcap_pft soilflx_pft"),
    ]:
        for k in keys.split():
            out[k] = getattr(src, k)
    for component, names in [
        (
            "thermosoil",
            "ptn cgrnd dgrnd cgrnd_snow dgrnd_snow pcapa_en temp_sol_beg soilcap soilflx shum_ngrnd_permalong lambda_snow stempdiag",
        ),
        ("enerbil", "soilcap_pft soilflx_pft soilcap soilflx"),
    ]:
        old = d._previous_state_component_fields(kw["previous_state"], component + "_previous_step_state")
        for k in names.split():
            if k in old and old[k] is not None:
                out["inlet_" + k] = old[k]
    return {k: jnp.asarray(v)[0] for k, v in out.items()}


def surface_fields(cv, kw, entry):
    from jax_orchidee.driver import orchestration as d

    output = {
        k: getattr(cv.module, k) for k in ("albedo", "emis", "z0m", "z0h", "roughheight", "alb_bare", "alb_veget")
    }
    for k in ("height", "soilalbedo_bg"):
        output[k] = d._previous_state_component_fields(kw["previous_state"], "diffuco_previous_step_state")[k]
    output["drysoil_frac"] = kw["hydrol"].diagnostics.drysoil_frac
    for k in ("shumdiag", "t2m", "tsoil", "humrel", "precip_rain", "gpp"):
        if k in entry:
            output["entry_" + k] = entry[k]
    return output


class Boundaries(Stages):
    def __init__(self):
        super().__init__(thermal=True)
        self.frames = Observer()

    @contextmanager
    def installed(self):
        import jax
        import jax.numpy as jnp

        from jax_orchidee.driver import orchestration as d

        with super().installed():
            original = d._paper_next_step_runtime_entry_payload_from_components
            energy = d.run_enerbil_first_step_local_from_precall
            condveg = d.run_condveg_first_step_module
            # Consume only within the same trace. Never hold a tracer after
            # the enclosing step or inject any saved value into a driver call.
            pending = {}

            def observed_energy(precall, **kw):
                result = energy(precall, **kw)
                pending["energy"] = energy_fields(precall, kw, result.step)
                return result

            def observed_condveg(**kw):
                result = condveg(**kw)
                pending["surface"] = result
                return result

            def entry(**kw):
                r = original(**kw)
                if r is not None:
                    groups = dict(
                        energy=pending.pop("energy"),
                        exchange=exchange_fields(kw),
                        heat=heat_fields(kw),
                        surface=surface_fields(pending.pop("surface"), kw, r),
                    )
                    values = {
                        f"{group}__{k}": jnp.asarray(v) for group, data in groups.items() for k, v in data.items()
                    }
                    jax.debug.callback(self.frames.record, kw["tstep"], values, ordered=True)
                return r

            d.run_enerbil_first_step_local_from_precall = observed_energy
            d.run_condveg_first_step_module = observed_condveg
            d._paper_next_step_runtime_entry_payload_from_components = entry
            try:
                yield self
            finally:
                pending.clear()
                d._paper_next_step_runtime_entry_payload_from_components = original
                d.run_condveg_first_step_module = condveg
                d.run_enerbil_first_step_local_from_precall = energy

    def finish(self, day, clock, row):
        import numpy as np

        frame = super().finish(day, clock, row)
        steps = range((day - 1) * 48, day * 48)
        rows = self.frames.rows
        verify(sorted(rows) == list(steps), "extended clock")
        for k in rows[steps.start]:
            a = np.stack([rows[i][k] for i in steps])
            verify(a.dtype.kind in "biuf" and np.isfinite(a).all(), ("non-finite boundary", k))
            frame[k] = a
        rows.clear()
        return frame


def wind(frame):
    """Restore lowered wind using the original host transform, outside the observed JIT.

    Returning the two intermediate products from the executable changes
    last bits of downstream GPP and resistance. Save raw forcing, both
    heights and actual previous roughness as the independent inputs.
    """
    from jax_orchidee.driver.sechiba_boundary import _driver_wind_at_scalar_height

    for k in ("u", "v"):
        lowered = _driver_wind_at_scalar_height(
            frame["forcing__" + k],
            zlev=frame["forcing__zlev"],
            zlevuv=frame["forcing__zlevuv"],
            z0=frame["exchange__wind_z0"],
        )
        frame["exchange__" + k] = lowered
        frame["energy__" + k] = lowered[:, None]


def check_previous(frame, old, index):
    import numpy as np

    verify(len(old) == 116 and set(old).issubset(frame), "archived variables")
    changes = {}
    for k, a in old.items():
        x, b = frame[k], a[index]
        verify(x.shape == b.shape and x.dtype == b.dtype, k)
        if not np.array_equal(x, b):
            verify(x.dtype.kind == "f", k)
            changes[k] = dict(
                count=int(np.count_nonzero(x != b)),
                peak=float(np.max(abs(x - b))),
                passed=bool(np.allclose(x, b, atol=0, rtol=2e-14)),
            )
    return changes


def run(args):
    start = perf_counter()
    proc, ident = runtime(args)
    import numpy as np

    from jax_orchidee.driver import orchestration as d

    verify(1 <= args.days <= (101 if args.site == "109" else 7), "days")
    old = args.source / (args.site + "-boundary")
    ref = json.loads((old / "run.json").read_bytes())
    raw = (old / "days.jsonl").read_bytes()
    verify(sha(raw) == ref["daily"] and sha((old / "stages.npz").read_bytes()) == ref["frames"], "control")
    rows = [json.loads(x) for x in raw.splitlines()]
    with np.load(old / "stages.npz", allow_pickle=False) as z:
        archive = {k: v[: args.days] for k, v in z.items()}
    state, receipt, deck, paths = initial_inputs(args.root, args.site, ident)
    for k in ("year", "site", "checkpoint_sha256", "forcing_sha256", "initial_clock"):
        verify(receipt[k] == ref[k], k)
    verify(sha(deck) == ref["deck_sha256"] and ref["runtime"]["source_sha256"] == ident["source_sha256"], "inputs")
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    cfg, ctx, checks = prepare(args.root, dest, receipt, deck, 1.0)
    metadata = dict(
        **identity(args),
        **paths,
        **checks,
        **receipt,
        runtime=ident,
        control=sha((old / "run.json").read_bytes()),
        scripts=scripts(
            ("compact_capture", "coupled_horizon", "delivery_capture", "delivery_observer", "stage_capture")
        ),
        differences=[],
        verified=0,
        lowered_wind="host recomputation from forcing and original driver roughness",
    )
    write(dest / "run.json", metadata)
    observer = Boundaries()
    captures = []
    states = []
    with observer.installed(), (dest / "days.jsonl").open("x", encoding="utf8") as log:
        for day in range(1, args.days + 1):
            result = transition(cfg, ctx, state, receipt["year"], day)
            verify(result.ready_for_day_end_state, day)
            if day == 1:
                ctx = result.prepared_context
            row = row_for(day, result, state)
            f = observer.finish(day, row["clock"], row)
            forcing = d._paper_compiled_forcing_day(
                ctx, year=receipt["year"], start_tstep=(day - 1) * 48, steps_per_stomate=48
            )
            for k in ("zlev", "zlevuv", "u", "v"):
                f["forcing__" + k] = np.asarray(getattr(forcing, k)).reshape(48)
            np.testing.assert_array_equal(f["forcing__u"], f["u"])
            np.testing.assert_array_equal(f["forcing__v"], f["v"])
            wind(f)
            delta = {k: [v, rows[day - 1][k]] for k, v in row.items() if rows[day - 1][k] != v}
            changes = check_previous(f, archive, day - 1)
            metadata["differences"].append(dict(day=day, ledger=delta, readouts=changes))
            matched = not delta and all(v["passed"] for v in changes.values())
            metadata["verified"] += int(matched)
            write(dest / "run.json", metadata)
            state = result.day_end_state
            captures.append(f)
            states.append(
                {
                    k: np.asarray(v)
                    for k, v in state.fields_by_component[SLOW].items()
                    if k
                    in (
                        "biomass",
                        "age",
                        "leaf_frac",
                        "leaf_age",
                        "assim_param",
                        "lai",
                        "moiavail_week",
                        "tsoil_month",
                        "soilhum_month",
                        "t2m_month",
                        "t2m_week",
                        "height",
                        "veget",
                        "veget_max",
                    )
                }
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print("compared", args.site, day, matched, len(f), process_time(), flush=True)
    # Do not publish unmatched data under an accepted name. A quarantined
    # diagnostic permits isolating which probe changed the computation.
    ok = metadata["verified"] == args.days
    for filename, sequence in [("boundary", captures), ("slow", states)]:
        if not ok:
            filename = "diagnostic_" + filename
        path = dest / (filename + ".npz")
        np.savez_compressed(path, **{k: np.stack([v[k] for v in sequence]) for k in sequence[0]})
        metadata[filename] = sha(path.read_bytes())
    metadata.update(
        fields=sorted(captures[0]),
        daily=sha((dest / "days.jsonl").read_bytes()),
        cpu_s=process_time(),
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(dest / "run.json", metadata)
    verify(ok, ("instrumentation mismatch", metadata["differences"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "source", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--site", choices=["109", "359"], required=True)
    parser.add_argument("--days", type=int, default=2)
    parser.add_argument("--cpu", type=int, default=10)
    run(parser.parse_args())
