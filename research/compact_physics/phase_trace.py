"""Check January half-hours against the independently restarted, paired trajectories."""

from functools import partial

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_model, compact_run
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, native_check, phase_long, phase_scan, phase_window


def original(site, state, params, days):
    end, (daily, (_, x, e, w, t, _, column, _)) = compact_model.integrate(site, state, params, days, trace=True)
    thermal = t.next_state
    fields = dict(
        soilflx=thermal.soilflx[:, :, 0],
        soilcap=thermal.soilcap[:, :, 0],
        pcapa_en=thermal.pcapa_en[:, :, 0, :, 1],
        temperature=thermal.ptn[:, :, 0, :, 1],
        surface=e.temp_sol,
        mc=column.soil.mc,
        roots=column.soil.roots,
        us=column.soil.us,
        growth=w.growth,
        shumdiag=w.shumdiag,
        stempdiag=thermal.stempdiag[:, :, 0],
        gpp=x.gpp,
    )
    return end, daily, fields


def metrics(a, b):
    diff = pairs.state_score(a, b)
    gap = abs(b["soilflx"] - a["soilflx"])
    over = gap > 1e-8 + 1e-10 * abs(a["soilflx"])
    diff["flux_steps"] = (np.flatnonzero(over) + 17569).tolist()
    diff["peak_clock"] = int(17569 + np.argmax(gap))
    return diff


def run(args, record):
    case, start, state, days = phase_window.january(args.root, args.case, record)
    native, source = native_check.linked(args, args.candidate)
    _, pair = native_check.linked(args, args.pair)
    folder, report = native_check.linked(args, (pair["candidate"], pair["candidate_sha"]))
    window, prior = native_check.linked(args, args.window)
    base = prior["sites"][case.site]
    verify(
        source["passed"]
        and source["year"] == 1962
        and pair["selected"] == "compact"
        and pair["passed"]
        and not pair["phase_beyond"]
        and source["identity"] == case.identity == pair["identity"] == report["identity"] == base["identity"]
        and not base["instrumentation"]["bits_different"],
        "source identity",
    )
    verify(report["sources"]["phase_long.py"] == record["sources"]["phase_long.py"], "long version")
    for k in ("phase_scan.py", "transition.py", "phase_window.py"):
        verify(report["sources"][k] == record["sources"][k] == prior["sources"][k], "candidate implementation: " + k)
    record.update(capture=args.candidate, window=args.window, pair=args.pair)
    ref = pkg.read_npz(native / "trace.npz", source["readout"]["trace"])
    np.testing.assert_array_equal(ref["clock"], np.arange(17569, 18913))
    plain = report["runs"]["plain"]
    day0 = phase_long.read(folder / "plain", plain, "1961")
    current = phase_long.restore(day0, 17520)
    record["initial_difference"] = pairs.state_score(pkg.flatten(state), day0)

    def simulate(name, fn, init, target):
        args_in = jax.block_until_ready(jax.device_put((start["site"], init, start["params"], days)))
        item = record[name] = {}
        exe, item["build"] = compact_run.compile_checked(fn, *args_in)
        out, item["call"] = compact_run.execute(exe, *args_in)
        if name == "legacy":
            end, daily, detail = jax.device_get(out)
        else:
            final, (daily, _, _, detail, _) = jax.device_get(out)
            end = final.column
            init = init.column
        fields = pkg.flatten(daily)
        item["control"] = control.delta({k: v[365:394] for k, v in target.items()}, fields)
        item["audit"] = compact_run.audit(fields, init, end, 0, 1962)
        item["steps"] = store.saved(args.output / (name + ".npz"), detail)
        return detail

    result = {}
    if case.site == phase_window.WARM:
        old = case.records["physical"]
        historic = pkg.read_npz(case.paths["physical"] / "daily.npz", old["files"]["daily"])
        result["legacy"] = simulate("legacy", original, state.column, historic)
    result["phase"] = simulate(
        "phase", partial(phase_scan.integrate, observe=True), current, phase_long.read(folder / "plain", plain, "daily")
    )
    half = (*origin.HALF_HOUR, *origin.PROFILES)
    block = phase_long.read(folder / "labels", report["runs"]["labels"], "labels-1965")
    record["step_control"] = control.delta({k: block[k][365:394] for k in half}, {k: result["phase"][k] for k in half})
    record["observations_neutral"] = not record["step_control"]["bits_different"] and all(
        not record[k]["control"]["bits_different"] for k in result
    )
    result["diagnostic"] = pkg.read_npz(window / case.site / "steps.npz", base["trace"])
    reference = {**ref, "mc": ref["moisture"]}
    values = {
        name: {k: v[1:].reshape(reference[k].shape) for k, v in fields.items() if k in reference}
        for name, fields in result.items()
    }
    keys = set(values["phase"])
    verify(
        keys
        == set(values["diagnostic"])
        == {
            "temperature",
            "surface",
            "pcapa_en",
            "soilflx",
            "soilcap",
            "frozen",
            "liquid",
            "roots",
            "us",
            "growth",
            "humrel",
            "qsurf",
            "gpp",
            "stempdiag",
            "shumdiag",
            "mc",
        },
        "missing phase diagnostics",
    )
    record["vs_native"] = {k: metrics({f: reference[f] for f in v}, v) for k, v in values.items()}
    if "legacy" in values:
        old = values["legacy"]
        record["same_inlet"] = metrics(old, {k: values["diagnostic"][k] for k in old})
    record["same_physics"] = metrics(values["phase"], values["diagnostic"])
    record["phase_events"] = {}

    def active(row, field, limit):
        v = row[field].reshape(len(ref["clock"]), -1)
        return v.max(-1) > 0 if limit is None else v.min(-1) <= limit

    for name, field, limit in (
        ("thermal", "temperature", 274.15),
        ("surface", "surface", 273.15),
        ("hydro", "frozen", None),
    ):
        expected = active(ref, field, limit)
        actual = active(values["phase"], field, limit)
        record["phase_events"][name] = dict(
            clocks=ref["clock"][actual].tolist(), different=int(np.count_nonzero(expected != actual))
        )
    record["extra_flux_checks_pass"] = all(not r["flux_steps"] for r in record["vs_native"].values())
    record["passed"] = (
        record["observations_neutral"]
        and not any(v["different"] for v in record["phase_events"].values())
        and not record["vs_native"]["phase"]["beyond"]
    )
    for k, v in record["vs_native"].items():
        print(k, v["worst"], v["max_scaled"], v["flux_steps"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=(phase_window.COLD, phase_window.WARM), candidate=True, comparisons=True)
