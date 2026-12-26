"""Replay January 1962 from each site's own Compact 1961 snapshot."""

from functools import partial

import jax
import numpy as np

from research.monthly_coarse_graining import compact_model, compact_run
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import multisoil_physics as physics
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, phase_scan, scope, transition
from .evidence import SITES, Frozen, audit

COLD = "249.0-113.0"
WARM = "141.0-075.0"
PINS = {
    "d6-02": "cdc7fabf06702282f6e112912e8463eb56e79f9ff96a221a26c0818ec2056cc9",
    "cold-native-01": "e85c22da4a2c8ad21868dd757e37217af98294f716cdc3ef1e9f9e789cd06872",
}


def original(root, name):
    folder = root / "outputs/research/compact-physics/20261226-domain-replay" / name
    return folder, store.sealed(folder, PINS[name])[0]


def prepare(root, site, record, last=1965):
    verify(site in scope.PANEL and site in SITES, "unregistered or mismatched station")
    case = Frozen(root, site)
    verify(case.ref["runtime"] == record["runtime"] and case.ref["physics"] == record["physics"], "runtime")
    record.update(
        site=site,
        identity=case.identity,
        deck=case.deck_record,
        inputs=case.pins["input"],
        reference=case.pins["native"],
        flags=transition.check_deck(case.deck),
        controls=physics.audit_deck(case.deck),
        arm="base",
        campaign_table=case.table_sha,
        training_ready=False,
    )
    start, days, _, _ = inputs.load(case.paths["input"], site, last=last, digest=case.pins["input"])
    physical.check_texture(start["site"], case.weather["njsc"])
    verify(case.weather["njsc"] == SITES[site], "registered soil texture")
    # DAYS can be used only after raw input verification (including snowfall).
    for name, amount in (("snowdz", 0.0), ("snowtemp", 273.15), ("snowrho", 50.0)):
        np.testing.assert_array_equal(start["site"].snow[name], amount)
    verify(np.min(start["site"].water.dh) > 0, "invalid CWRR layer thickness")
    record.update(through=last, first_clock=int(days.end_clock[0]) - 47, last_clock=int(days.end_clock[-1]))
    return case, start, days


def january(root, site, record):
    case, start, days = prepare(root, site, record)
    prior, report = original(root, "d6-02")
    certified = store.sealed(prior / site, report["sites"][site])[0]
    verify(certified["input_identity"] == case.identity, "different input")
    if site == COLD:
        name, pin = case.rejection_pin()
        verify(certified["replay"]["failure"] == pin, "failure")
        audit.checked(case.parent / name / "failure.json", pin)
    else:
        case.read("physical")
        name = case.paths["physical"].name
    token = certified["replay"]["diagnostic_restart"]
    data = pkg.read_npz(case.parent / name / "1961.npz", token)
    state = transition.warm_origin(pkg.rebuild(data)["column"])
    verify(state.clock == 17520, "wrong restart")
    record.update(
        restart=token, restart_source=name, diagnostic=True, first_clock=17521, last_clock=18912, through=1962
    )
    return case, start, state, compact_run.interval(days, 17520, 365, 29)


def summarize(stats):
    return {
        k: int(v.sum()) if k.endswith("_steps") else float(v.min() if k == "min_surface" else v.max())
        for k, v in stats.items()
    }


def times(mask, start):
    return (np.flatnonzero(mask) + start).tolist()


def compare_cold(root, case, detail):
    folder, r = original(root, "cold-native-01")
    verify(
        r["identity"] == case.identity
        and r["checks"]["different"] == 0
        and r["checks"]["source_clock"] == [17569, 18912],
        "native trace",
    )
    ref = pkg.read_npz(folder / "1962.npz", r["file"])
    result = {}
    for k in ("temperature", "bare_temperature", "surface", "frozen", "mc", "gpp"):
        x = detail[k][1:].reshape(ref[k].shape)
        gap = abs(x - ref[k])
        tol = 1e-8 + 1e-10 * abs(ref[k])
        result[k] = dict(
            max_abs=float(gap.max()),
            beyond=int((gap > tol).sum()),
            zero_difference=int(((x == 0) != (ref[k] == 0)).sum()),
        )
    metrics = dict(
        thermal=times(detail["temperature"].min(-1) <= 274.15, 17521),
        hydro=times(detail["frozen"].max(-1) > 0, 17521),
        subzero_surface=times(detail["surface"] <= 273.15, 17521),
    )
    verify(not ref["snowdz"].any(), "snow at reference station")
    verify(
        metrics["thermal"] == times(ref["temperature"].min(-1) <= 274.15, 17569)
        and metrics["hydro"] == times(ref["frozen"].max(-1) > 0, 17569)
        and metrics["subzero_surface"] == times(ref["surface"] <= 273.15, 17569),
        "event mismatch",
    )
    return dict(metrics=metrics, fields=result, reference=PINS["cold-native-01"])


def run(args, record):
    verify(len(args.sites) == len(set(args.sites)), "duplicate")
    record["sites"] = {}
    kernels = {}
    record["builds"] = {}

    def execute(key, fn, args):
        if key not in kernels:
            kernels[key], record["builds"][key] = compact_run.compile_checked(fn, *args)
        out, wall = compact_run.execute(kernels[key], *args)
        return jax.device_get(out), wall

    for site in args.sites:
        row = record["sites"][site] = dict(runtime=record["runtime"], physics=record["physics"])
        case, start, state, days = january(args.root, site, row)
        values = jax.device_put((start["site"], state, start["params"], days))
        (end, (daily, stat, _, detail, _)), row["call"] = execute(
            "observe", partial(phase_scan.integrate, observe=True), values
        )
        (baseline, (plain, _, _, _, _)), row["control_call"] = execute("plain", phase_scan.integrate, values)
        fields = pkg.flatten(daily)
        row["instrumentation"] = control.delta(
            pkg.flatten(dict(state=baseline, daily=plain)), pkg.flatten(dict(state=end, daily=daily))
        )
        row["audit"] = compact_run.audit(fields, state.column, end.column, 0, 1962)
        row["summary"] = summarize(stat)
        verify(all(np.isfinite(v).all() for v in detail.values()), "nonfinite observations")
        sub = args.output / site
        sub.mkdir()
        row["trace"] = store.saved(sub / "steps.npz", detail)
        row["daily"] = store.saved(sub / "daily.npz", fields)
        row["end"] = store.saved(sub / "end.npz", pkg.flatten(end))
        if site == COLD:
            row["comparison"] = compare_cold(args.root, case, detail)
        else:
            ref = case.records["physical"]
            old = pkg.read_npz(case.paths["physical"] / "daily.npz", ref["files"]["daily"])
            row["warm"] = control.delta({k: v[365:394] for k, v in old.items()}, fields)
            legacy_args = (values[0], values[1].column, *values[2:])
            (prev, rows), row["legacy_call"] = execute("legacy", compact_model.integrate, legacy_args)
            row["legacy_control"] = control.delta({k: v[365:394] for k, v in old.items()}, pkg.flatten(rows))
            row["phase_vs_legacy"] = control.delta(
                pkg.flatten(dict(state=prev, daily=rows)), pkg.flatten(dict(state=baseline.column, daily=plain))
            )
        native = case.full()
        series = np.column_stack(
            [
                fields["obs"],
                fields["carbon.live_carbon"],
                np.zeros(29),
                fields["carbon.death"],
                fields["carbon.turnover"],
            ]
        )
        row["ten"] = audit.ten(native.days[365:394], series)
        row["passed"] = bool(
            row["ten"]["passed"]
            and row["instrumentation"]["bits_different"] == 0
            and (
                all(not u["beyond"] for u in row["comparison"]["fields"].values())
                if site == COLD
                else row["warm"]["bits_different"] == row["legacy_control"]["bits_different"] == 0
            )
        )
        print(site, row["summary"], row["ten"]["max_abs"], row["passed"], flush=True)
    record["passed"] = all(r["passed"] for r in record["sites"].values())


if __name__ == "__main__":
    experiment.execute(run, sites=(COLD, WARM))
