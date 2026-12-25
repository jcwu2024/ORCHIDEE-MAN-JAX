"""D6 train-block transfer diagnostic. Frozen D4 M96, autonomous 1961-2010, nominal deck only."""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import verify

MODEL = "m96-18"
DAYS = 50 * 365


def frozen(root):
    import numpy as np

    from . import growth_run, large_eval_core, large_runtime
    from .multisoil_net import CHANNELS

    published = json.loads(Path(__file__).with_name("GROWTH_RUNTIME_MANIFEST.json").read_bytes())
    (pin,) = [row["package"] for row in published if row["model"] == MODEL]
    folder = root / growth_run.OUT / MODEL / "runtime-01" / "model"
    manifest, _ = large_runtime.read(folder, "model", pin)
    verify(
        manifest["model"] == "m96"
        and manifest["fit"]["step"] == 1404
        and manifest["fit"]["weights"] == manifest["network"],
        "D4 terminal M96",
    )
    weights, norm, _ = large_runtime.weights(folder, pin)
    width = weights["input"][1].size + weights["decoder"][1].size
    extended = dict(weights, soil=np.zeros((len(CHANNELS), width), dtype=np.float64))
    runners = dict(
        original=large_eval_core.Runner(weights, norm),
        transfer=large_eval_core.Runner(extended, norm),
    )
    return runners, dict(package=pin, **manifest, soil="m96_soil frozen zero projection", shape=extended["soil"].shape)


def check_transfer(runners, site):
    import jax
    import numpy as np

    from . import large_model, multisoil_net

    old, norm = runners["original"]._weights
    new, scales = runners["transfer"]._weights
    verify(bool(large_model._verified_texture(site, new)), "soil mismatch")
    np.testing.assert_array_equal(new["soil"], 0)
    adjusted = multisoil_net.condition(new, site.heat.njsc)
    del adjusted["soil"]
    jax.tree.map(lambda a, b: np.testing.assert_array_equal(a, b, strict=True), (old, norm), (adjusted, scales))


def selection(sites, retries, scope):
    verify(sites and len(set(sites)) == len(sites) <= 8, "unique D6 subset required")
    verify(set(retries) <= set(sites) and len(retries) == len(set(retries)), "unknown pairs retry")
    result = {}
    for site in sites:
        verify(scope(site) in (2, 3, 5, 7), "outside expansion textures")
        result[site] = "pairs-02" if site in retries else "pairs-01"
    return result


def admit(pair):
    verify(
        pair["passed"]
        and pair["full"]
        and pair["through"] == 2010
        and pair["native_match"]
        and pair["trace_and_regression"]
        and not pair["invalid_years"]
        and set(pair["annual"]) == set(map(str, range(1961, 2011)))
        and all(x["passed"] for x in pair["annual"].values()),
        "require complete admitted native comparison",
    )


def attempts(parent, stage):
    from . import teacher50_store as store

    for number in range(4, 0, -1):
        folder = parent / f"{stage}-{number:02}"
        if (folder / "complete.json").is_file():
            report, pin = store.sealed(folder)
            yield folder, report, pin


def reference(root, site, pair_name):
    import jax
    import numpy as np

    from . import multisoil_cache as cache
    from . import multisoil_common as common
    from . import multisoil_pairs as pairs
    from . import teacher50_store as store

    verify(pair_name in ("pairs-01", "pairs-02"), "unknown pair attempt")
    parent = common.station(root, site)
    pair, token = common.verified(parent / pair_name, site, "pairs")
    admit(pair)
    pins = {"pairs": token}
    reports, paths = {}, {}
    for stage, key in (
        ("input", "inputs"),
        ("physical", "physical"),
        ("labels", "labels"),
        ("control", "control"),
        ("native", "native"),
    ):
        match = next((p for p, _, pin in attempts(parent, stage) if pin == pair[key]), None)
        verify(match is not None, "missing pinned " + stage)
        paths[stage] = match
        reports[stage], pins[key] = common.verified(match, site, stage, pair[key])
    weather, physical, labels, ctl, native = reports.values()
    verify(
        all(r["runtime"] == weather["runtime"] for r in (physical, labels, native))
        and native["source"] == common.scripts(pairs.native.SOURCES)
        and weather["njsc"] == native["njsc"],
        "matched native source and runtime",
    )
    verify(
        weather["initial_clock"] == 0
        and native["last_clock"] == physical["audit"]["last_clock"] == 876000
        and weather["paper"] == labels["paper"] == physical["paper"] == native["paper"]
        and weather["materials"] == labels["materials"] == physical["materials"]
        and weather["seed_gC"] == physical["audit"]["amount"]
        and physical["inputs"] == labels["inputs"] == ctl["inputs"] == pins["inputs"]
        and ctl["labels"] == pins["labels"]
        and ctl["physical"] == pins["physical"]
        and ctl["passed"]
        and ctl["trace"]["bits_different"] == 0
        and pair["compact_version"] == pairs.check_sources(weather, physical, labels, ctl),
        "unmatched native and compact controls",
    )
    match = next(
        (
            (p, digest)
            for p, r, digest in attempts(parent, "cache")
            if "base" in r["arms"] and all(r.get(k) == pins[k] for k in ("inputs", "control", "labels"))
        ),
        None,
    )
    verify(match is not None, "missing matched baseline cache")
    folder, token = match
    paths["cache"] = folder
    row, pins["cache"] = common.verified(folder, site, "cache", token)
    ledger = next(((p, h) for p, report, h in attempts(parent, "ledger") if report.get("cache") == token), None)
    verify(ledger is not None, "missing independent daily audit")
    paths["ledger"], audit_pin = ledger
    audit, pins["ledger"] = common.verified(paths["ledger"], site, "ledger", audit_pin)
    verify(
        audit["arms"]["base"]["signed"]["passed"]
        and all(audit[k] == pins[k] for k in ("inputs", "labels", "control", "physical")),
        "nominal ledger mismatch",
    )
    verify(
        row["source"] == common.scripts(cache.SOURCES)
        and row["years"] == weather["years"]
        and row["paper"] == weather["paper"]
        and row["materials"] == weather["materials"]
        and row["label_sources"] == labels["source"]
        and all(row[k] == pins[k] for k in ("inputs", "control", "labels"))
        and row["arms"]["base"]["checks"]["2010"]["days"] == DAYS,
        "unmatched training cache",
    )
    ex, raw = cache.read_data(folder, site, row, "base", last=2010)
    np.testing.assert_array_equal(ex.params, ex.case.params, strict=True)
    np.testing.assert_array_equal(ex.case.params, weather["paper"]["parameter_readback"])
    verify(float(ex.case.seed[:12].sum()) == weather["seed_gC"], "cohort mismatch")
    start, days, expected, _ = cache.inputs.load(paths["input"], site, digest=pins["inputs"], with_raw=True)
    store.equal(raw, expected)
    del raw, expected
    jax.tree.map(
        lambda a, b: np.testing.assert_array_equal(a, b, strict=True),
        ex.case,
        type(ex.case)(**start, days=days),
    )
    del start, days
    daily = store.pkg.read_npz(paths["physical"] / "daily.npz", physical["files"]["daily"])
    store.equal({"obs": ex.obs}, {"obs": daily["obs"]})
    verify(len(ex.obs) == DAYS, "50 full years required")
    np.testing.assert_array_equal(ex.case.days.end_clock, daily["clock"])
    rows = [pair["annual"][str(y)] for y in store.YEARS]
    np.testing.assert_array_equal(ex.obs[364::365, 2:4], [r["compact"] for r in rows])
    native_stock = np.asarray([r["native"] for r in rows])
    return (
        ex.case,
        ex.obs,
        native_stock,
        dict(
            pins=pins,
            pair=pair_name,
            njsc=common.scope(site),
            params=ex.params.tolist(),
            stages={key: value.name for key, value in paths.items()},
            initial=row["initial"],
            compact_version=pair["compact_version"],
            exposure="old_training" if weather["njsc"] == 2 else "new_sites_in_training_blocks",
        ),
    )


def errors(annual, reference):
    import numpy as np

    from .large_eval_score import WINDOWS

    verify(annual.shape == reference.shape == (50, 2), "complete annual stocks")
    verify(np.isfinite(annual).all() and np.isfinite(reference).all(), "finite stocks")
    result = {}
    delta = annual - reference
    # Subtract the previous end-of-year gap, including zero at the cold origin.
    for key, (first, last) in WINDOWS.items():
        residual = delta[first - 1961 : last - 1960]
        opening = delta[first - 1962] if first > 1961 else np.zeros(2)
        result[key] = dict(
            mae=np.abs(residual).mean(0).tolist(),
            bias=residual.mean(0).tolist(),
            end_bias=residual[-1].tolist(),
            net_change_abs=np.abs(residual[-1] - opening).tolist(),
        )
    return result


def control(original, case, signed, call, obs, boundary):
    """A rejected trajectory is never scored. Compare only its checked diagnostics."""
    import jax
    import numpy as np

    from . import large_eval as ev

    old, x, y = original.forecast(case, signed=signed)
    ev.admissible(old, x, y, signed, DAYS)
    np.testing.assert_array_equal(old["parameters"], case.params)
    verify(old["status"] == call["status"], "USDA2 entry changed")
    if obs is not None:
        jax.tree.map(lambda a, b: np.testing.assert_array_equal(a, b, strict=True), (obs, boundary), (x, y))
    else:
        for k in ("reason", "first_failure_clock", "first_invalid_carbon_clock", "carbon_valid_prefix_days"):
            verify(old[k] == call[k], "USDA2 rejection changed: " + k)
    return old


def evaluate(folder, runner, case, target, native, row, original=None):
    import numpy as np

    from . import large_eval as ev
    from . import large_eval_core as core
    from . import large_eval_report as audit
    from . import large_eval_score as score
    from . import teacher50_store as store

    audit.observations(target)
    reference = core.annual(target)
    row.update(
        physical=store.saved(folder / "physical.npz", dict(obs=target, annual=reference, native_stock=native)),
        physical_negative_days=int((target[:, 0] < 0).sum()),
        modes={},
    )
    for mode in score.MODES:
        signed = mode == "signed"
        call, obs, boundary = runner.forecast(case, signed=signed)
        item = row["modes"][mode] = dict(call=call, checksum=None)
        np.testing.assert_array_equal(call["parameters"], case.params)
        verify(call["initial_clock"] == 0, "cold entrance")
        passed = ev.admissible(call, obs, boundary, signed, DAYS)
        if original is not None:
            item["original"] = control(original, case, signed, call, obs, boundary)
        if not passed:
            continue
        audit.observations(obs, call)
        annual = core.annual(obs)
        item.update(
            checksum=store.saved(folder / (mode + ".npz"), dict(obs=obs, annual=annual)),
            errors_vs_native=errors(annual[:, :2], native),
        )
        del boundary


def summarize(rows, registered, modes):
    import numpy as np

    result = {}
    for exposure, textures in (("old_training", {2}), ("new_sites_in_training_blocks", {3, 5, 7})):
        members = [s for s, cls in registered.items() if cls in textures]
        attempted = [s for s in members if s in rows]
        group = result[exposure] = dict(registered=members, attempted=attempted, modes={})
        for mode in modes:
            calls = {s: rows[s]["modes"][mode] for s in attempted}
            passed = [s for s in attempted if calls[s]["checksum"]]
            failures = {s: calls[s]["call"]["reason"] for s in attempted if s not in passed}
            averages = {}
            if passed:
                scores = [calls[s]["errors_vs_native"] for s in passed]
                for key, stats in scores[0].items():
                    averages[key] = {k: np.mean([v[key][k] for v in scores], axis=0).tolist() for k in stats}
            group["modes"][mode] = dict(
                accepted=passed,
                failures=failures,
                station_means=averages,
                n_registered=len(members),
                n_attempted=len(attempted),
                n_accepted=len(passed),
            )
    return result


def run(args):
    from . import expand_direct
    from . import multisoil_common as common
    from . import teacher50_store as store
    from .expand_plan import NAME, SITES
    from .large_eval import SOURCES
    from .large_eval_score import CARBON, MODES

    sites = selection(args.site, args.pairs_02, common.scope)
    verify(set(sites) <= set(SITES) and common.CAMPAIGN == NAME, "D6 only")
    verify(args.output.resolve().parent == (args.root / common.OUT).resolve(), "campaign directory")
    prefix = "direct" if args.direct else "baseline"
    reader = expand_direct.reference if args.direct else reference
    verify(re.fullmatch(prefix + "-[0-9]{2}", args.output.name), "separate comparison directory required")
    args.output.mkdir(exist_ok=False)
    start = perf_counter(), process_time()
    proc, runtime = common.runtime(args)
    runners, weights = frozen(args.root)
    sources = (
        *SOURCES,
        "expand_plan",
        "expand_baseline",
        "large_runtime",
        "large_eval_report",
        "large_speed",
        "multisoil_net",
        "multisoil_cache",
        "multisoil_pairs",
        "expand_direct",
        "bridge_origin_data",
        "multisoil_input",
        "multisoil_native",
    )
    record = dict(
        **common.identity(args),
        runtime=runtime,
        weights=weights,
        plan=common.PLAN,
        supplement=expand_direct.PROTOCOL if args.direct else None,
        annual_columns=CARBON,
        daily_columns=common.compact_run.OBS,
        years=store.YEARS,
        purpose="training block transfer only, no parameter interventions or independent tests",
        selected=sites,
        stations={},
        source=common.scripts(sources),
        campaign=common._campaign_id(),
    )
    verify(record["physics"] == common.native.PHYSICS and runtime["source_sha256"] == store.PACKAGE, "physics")
    verify(Path(record["module"]).resolve().parents[1] == common.HERE.parents[1], "package path")
    rows = {}
    for site, pair in sites.items():
        before = perf_counter(), process_time()
        case, obs, native, row = reader(args.root, site, pair)
        folder = args.output / site
        folder.mkdir()
        row.update(site=site, reading=store.elapsed(before))
        check_transfer(runners, case.site)
        original = runners["original"] if row["njsc"] == 2 else None
        evaluate(folder, runners["transfer"], case, obs, native, row, original)
        del case, obs
        row.update(**store.elapsed(before))
        record["stations"][site] = store.seal(folder, row)
        rows[site] = row
        for mode, item in row["modes"].items():
            print(site, mode, item["call"]["status"], item["call"].get("reason"), flush=True)
    record.update(**store.elapsed(start), peak_mib=proc.memory_info().peak_wset / 2**20)
    record["groups"] = summarize(rows, SITES, MODES)
    verify(record["source"] == common.scripts(sources), "source changed")
    print("baseline", store.seal(args.output, record), record["groups"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "cache", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--site", nargs="+", required=True)
    parser.add_argument("--pairs-02", nargs="+", default=[])
    parser.add_argument("--direct", action="store_true", help="separate full JAX diagnostic, no compact labels")
    run(parser.parse_args())
