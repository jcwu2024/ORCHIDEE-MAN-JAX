"""Evaluate one frozen D3 fit on the full registered comparison roster. No intermediate correction."""

from time import perf_counter, process_time

import numpy as np

from . import bridge_origin_score as prior
from . import large_data as data
from . import large_eval_score as score
from . import large_fit as fit
from . import large_reference as ref
from . import large_run as run
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_report as release
from .delivery_capture import verify
from .fit_horizon import write

METHOD = "84005f6da22fcd6f2b2598273f47251c7632e545842494ce3bd8b34bac3a2d0a"
SOURCES = tuple(
    dict.fromkeys(
        (
            *fit.SOURCES,
            *ref.SOURCES,
            "bridge_origin_score",
            "response_choices",
            "shared_score",
            "large_eval_core",
            "large_eval_score",
            "large_eval",
        )
    )
)


def contract():
    store.origin.verified(bulk.HERE / "LARGE_EVAL_METHOD.md", METHOD)
    return dict(method=METHOD, response=ref.pilot.D1, initial=ref.origin.FROZEN)


def setup(root, cohort, model, fit_digest, release_digest, record):
    verify(len(fit_digest) == 64, "missing fit pin")
    p, norm, stamp = fit.weights(root, cohort, model, pin=fit_digest)
    ds, old_norm, _ = run.prepared(root, cohort, stamp["release"], stamp["prepare"])
    verify(data.encode(old_norm) == data.encode(norm), "normalization changed")
    if cohort == "P3":
        verify(stamp["release"] == release_digest, "unmatched P3 release")
    evaluation = data.Dataset(root, "P3", release_digest)
    roster = evaluation.roster
    trained = tuple(k for k in release.candidates(cohort) if k in roster)
    verify(ds.sites == trained and ds.roster == {k: roster[k] for k in trained}, "changed training set")
    verify(tuple(k for k in release.candidates("P3") if k in roster) == evaluation.sites, "evaluation order")
    record.update(evaluation=contract(), fit=stamp, trained=trained, roster=roster)
    return p, norm, roster


def admissible(r, obs, fields, signed, days):
    """Only a checked scientific failure can be retained as an unsupported forecast."""
    verify(r["days"] == days and r["signed"] is signed, "wrong execution mode")
    if r["status"] == "failed":
        verify(
            r["phase"] == "checked"
            and bool(r["reason"])
            and "diagnostics_error" not in r
            and obs is None
            and fields is None
            and r["last_clock"] is None,
            "forecast execution error: " + str(r.get("error")),
        )
        return False
    verify(
        r["status"] == "ok"
        and obs.shape == (days, 6)
        and np.isfinite(obs).all()
        and fields is not None
        and r["first_day_clock"] == 48
        and r["last_clock"] == 48 * days
        and r["carbon_valid_prefix_days"] == days
        and max(r["closure"].values()) < 1.0e-8
        and (signed or r["negative_days"] == 0),
        "inconsistent accepted trajectory",
    )
    return True


def common_prefix(short, original):
    n = ref.PROBE_DAYS
    verify(short.shape == (n, 6) and original.shape == (ref.DAYS, 6), "prefix shape")
    return ref.origin.compare(dict(obs=short), dict(obs=original[:n]))


def forecast(runner, case, mode, key, logs):
    signed = mode == "signed"
    r, obs, fields = runner.forecast(case, signed=signed)
    logs[key] = r
    days = ref.DAYS if key == "full" else ref.PROBE_DAYS
    ok = admissible(r, obs, fields, signed, days)
    np.testing.assert_array_equal(r["parameters"], case.params)
    verify(ok == (obs is not None), "missing forecast")
    return obs, fields


def mode_result(runner, mode, case, z, targets, folder, result):
    from . import large_eval_core as core

    calls = result["calls"] = {}
    result.update(outcome=None, response=None, checksum=None, prefix=None)
    fields = {}
    obs, boundary = forecast(runner, case, mode, "full", calls)
    if obs is not None:
        annual = core.annual(obs)
        process = core.process_errors(boundary, z)
        result["outcome"] = score.yearly(annual, core.annual(z["obs"]), process)
        fields.update(obs=obs, annual=annual, process=process)
    del boundary
    if targets is not None:
        probes = {}
        for arm in ref.ARMS:
            current = ref.intervention(case, arm)
            short, water = forecast(runner, current, mode, arm, calls)
            del water
            if short is not None:
                probes[arm] = short
                fields["probe_" + arm] = short
        if obs is not None:
            verify("base" in probes, "complete 50-year trajectory but failed six-year prefix")
            result["prefix"] = common_prefix(probes["base"], obs)
        if tuple(probes) == ref.ARMS:
            result["response"] = prior.response(targets, probes)
    if fields:
        result["checksum"] = store.saved(folder / (mode + ".npz"), fields)


def site_result(root, folder, site, spec, runner, result):
    from . import large_eval_core as core

    start = perf_counter(), process_time()
    folder.mkdir(exist_ok=False)
    case, z = ref.physical(root, site, spec)
    targets, check = ref.probes(root, site, case, z) if site in ref.SITES else (None, None)
    archive = dict(obs=z["obs"], annual=core.annual(z["obs"]))
    if targets is not None:
        archive.update({"probe_" + k: v for k, v in targets.items()})
    result.update(
        site=site,
        spec=spec,
        params=case.params.tolist(),
        ARJV=float(case.site.arjv),
        response_identity=check,
        physical=store.saved(folder / "physical.npz", archive),
        reading=store.elapsed(start),
        modes={},
    )
    for mode in score.MODES:
        r = result["modes"][mode] = {}
        mode_result(runner, mode, case, z, targets, folder, r)
        write(folder / (mode + ".json"), r)
    result.update(store.elapsed(start))
    return store.seal(folder, result)


def work(args, record):
    from .large_eval_core import Runner

    p, norm, roster = setup(args.root, args.cohort, args.model, args.fit, args.release, record)
    runner = Runner(p, norm)
    record.update(sites={}, response_sites=ref.SITES)
    for site, spec in roster.items():
        record["active"] = row = dict(site=site)
        pin = site_result(args.root, args.output / site, site, spec, runner, row)
        record["sites"][site] = pin
        del record["active"]
        calls = [row["modes"][mode]["calls"]["full"] for mode in score.MODES]
        print(
            args.cohort,
            args.model,
            len(record["sites"]),
            site,
            *[c["status"] for c in calls],
            round(row["wall_s"], 3),
            pin,
            flush=True,
        )
    verify(record["evaluation"] == contract(), "changed evaluation method")
    verify(roster == data.Dataset(args.root, "P3", args.release).roster, "changed comparison set")


if __name__ == "__main__":
    parser = run.options(__doc__, ["eval"])
    parser.add_argument("--fit", required=True, help="digest of the fit's final joint stage")
    args = parser.parse_args()
    run.job(args, SOURCES, work)
