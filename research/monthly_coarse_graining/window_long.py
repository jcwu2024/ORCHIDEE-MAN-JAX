"""Continuous 48-year training-region diagnostics for the matched window fits."""

import argparse
import os
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "fit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


# Pin and establish numeric environment before numerical imports in the CLI.
# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([args.cpu])

import numpy as np

from . import compact_package as package
from . import (
    daily_run,
    long_panel,
    long_shared,
    rooted_assess,
    scale2_teacher,
    shared_assess,
    shared_data,
    shared_score,
    signed_audit,
    weak_directions,
)
from .compact_audit import read_json, sha
from .compact_run import OBS, interval
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .expand_teacher import compare_metric
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = Path("outputs/research/monthly_coarse_graining")
PANEL = BASE / "compact_20261219/panel"
OLD_LONG = BASE / "shared_20261219/long_panel"
NEW_LONG = BASE / "scaling_round2_dbca2c43/long_ext"
CLOCK = 35040
DAYS = 48 * 365
END_CLOCK = 876000
NEW = ("273.0-109.0", "115.0-123.0", "331.0-067.0", "009.0-087.0", "193.0-079.0", "249.0-111.0")
SITES = (*long_panel.SITES, *NEW)
MAIN = ("021.0-111.0", "189.0-093.0", "313.0-079.0", *NEW[:5])
EXTRA = NEW[-1]
OLD_FAILURE = "083.0-113.0"
WINDOWS = dict(first6=(1963, 1968), middle18=(1969, 1986), future24=(1987, 2010), full=(1963, 2010))
BACKENDS = ("strict", "signed")
PROTOCOL = Path(__file__).with_name("WINDOW_PROTOCOL.md")
SOURCES = tuple(
    dict.fromkeys(
        rooted_assess.Rooted.sources
        + signed_audit.SOURCES
        + scale2_teacher.SOURCES
        + ("weak_directions", "long_shared", "long_panel", "shared_score", "window_fit", "window_long")
    )
)


def score_period(reference, prediction, first, last):
    """Same-window physical scale and six equally weighted normalized RMSEs."""
    result = long_shared.period_summary(reference, prediction, first, last)
    ref, pred = shared_score.periods(reference), shared_score.periods(prediction)
    scales = np.maximum([shared_score.rms(values) for values in ref], shared_score.FLOOR)
    errors = np.array([shared_score.rms(b - a) for a, b in zip(ref, pred, strict=True)])
    ratios = errors / scales
    result.update(
        T=float(ratios.mean()),
        components=dict(zip(OBS, ratios.tolist(), strict=True)),
        scale=dict(zip(OBS, scales.tolist(), strict=True)),
        raw_rmse=dict(zip(OBS, errors.tolist(), strict=True)),
        stock_end_error={OBS[i]: float(prediction[-1, i] - reference[-1, i]) for i in shared_score.STOCK},
    )
    return result


def periods(reference, prediction):
    """Continuous forecast sliced only at scoring time."""
    verify(reference.shape == prediction.shape == (DAYS, len(OBS)), "48-year observations")

    def window(first, last):
        start = (first - 1963) * 365
        stop = (last - 1963 + 1) * 365
        return score_period(reference[start:stop], prediction[start:stop], first, last)

    out = {key: window(*years) for key, years in WINDOWS.items()}
    out["annual"] = [window(year, year) for year in range(1963, 2011)]
    return out


def frozen_references(root, original):
    """Bind the original training roster and both sealed physical studies; no other partition."""
    verify(
        original["group"] == "train"
        and original["selection"] == shared_data.SELECTION
        and original["prefix"] is None
        and len(original["rows"]) == 32,
        "full original training roster",
    )
    admitted = {r["site"] for r in original["rows"] if r["status"] == "admitted"}
    verify(
        len(admitted) == 29 and set(SITES) <= admitted and original == shared_data.roster(root / PANEL, "train"),
        "only fixed admitted original training sites",
    )
    old = root / OLD_LONG
    old_rows = {}
    for site in long_panel.SITES:
        years, receipt = long_shared.fixed_physics(old, site)
        verify(years == (None if site == OLD_FAILURE else 48), "original fixed physical admission")
        old_rows[site] = receipt
    new = root / NEW_LONG
    plan, selection, rows = scale2_teacher.plan_contract(SimpleNamespace(output=new), False)
    full, seal = scale2_teacher.load_sealed(new, "long-ext")
    actual = scale2_teacher.summary(new, rows, selection)
    verify(
        all(full[k] == v for k, v in actual.items())
        and tuple(plan["order"]) == NEW
        and plan["selection"] == original["selection"]
        and tuple(plan["anchors"]) == MAIN[:3]
        and full["denominator"] == 6
        and full["physical_verified"] == 6,
        "complete sealed long-extension cohort",
    )
    new_rows = {}
    for row, receipt in zip(rows, full["rows"], strict=True):
        site = row["site"]
        verify(
            receipt["site"] == site
            and receipt["physical_verified"]
            and receipt["status"] == ("physical_failed" if site == EXTRA else "admitted"),
            "fixed base/label admission",
        )
        if site == EXTRA:
            verify(
                receipt["arm_status"]["vc90"] == "physical_failed"
                and all(receipt["arm_status"][a] == "admitted" for a in ("base", "vc110", "slow_minus", "slow_plus")),
                "retained extra six-year site",
            )
        new_rows[site] = (row, receipt)
    manifests = dict(
        original=sha(old / "manifest.json"),
        extension=seal,
        extension_selection=selection,
        physical_order=list(SITES),
        main=list(MAIN),
        extra=EXTRA,
        physical_failure=OLD_FAILURE,
    )
    return old_rows, new_rows, manifests


def old_input(root, site, status, ident):
    verify(
        site in long_panel.SITES and site != OLD_FAILURE and status["primary_status"] == "pass", "original 48-year base"
    )
    args = SimpleNamespace(root=root, panel=root / PANEL, physical=root / OLD_LONG)
    case, target, proof = long_shared.verify_and_load(args, site, 48, ident)
    receipt = read_json(args.physical / f"{site}-48-result.json", status["primary_receipt"])
    verify(
        receipt["verification"]["control"]["daily"] == proof["control"]["daily"]
        and receipt["verification"]["case"]["case"] == case.origin["case"],
        "original physical receipt lineage",
    )
    return case, target, dict(study="original", status=status, verification=proof)


def new_input(root, row, expected, selection, ident):
    """Revalidate both fully admitted and partial-label sites' independent original-base truth."""
    site = row["site"]
    folder = root / NEW_LONG
    site_receipt, site_sha = scale2_teacher.validate_site(folder, row, selection, rehash=True)
    verify(
        dict(**site_receipt, receipt_sha256=site_sha) == expected and site_receipt["physical_verified"],
        "new physical admission index",
    )
    num = site_receipt["attempts"][-1]["attempt"]
    attempt = scale2_teacher.attempt_path(folder, row, num)
    physical, physical_sha = scale2_teacher.load_sealed(attempt, "physical")
    trial, trial_sha = scale2_teacher.inspect_attempt(folder, row, selection, num, False)
    verify(
        all(trial["checks"][k] == physical[k] for k in ("weather", "case", "control"))
        and trial_sha == site_receipt["attempts"][-1]["sha256"],
        "new physical admission receipt",
    )
    args = SimpleNamespace(root=root)
    w = scale2_teacher.weather_check(args, row, attempt)
    c = scale2_teacher.case_check(args, row, attempt, w)
    p = scale2_teacher.base_check(args, row, attempt, c)
    verify(
        physical == dict(weather=w, case=c, control=p) and p["last_clock"] == END_CLOCK, "new long reference changed"
    )
    data, origin, met = package.load(attempt / "cases" / site, ident, long_panel.PHYSICS, learned=False)
    static, state, params, days, weights, norm = data
    verify(
        weights is None
        and norm is None
        and origin["case"] == c["case"]
        and [a["year"] for a in met["years"]] == list(range(1963, 2011)),
        "new long numeric case",
    )
    target = long_panel.read_checked(attempt / "control" / site / "daily.npz", p["daily"])
    case = shared_data.Case(static, state, params, interval(days, int(state.clock), 0, DAYS), origin)
    return (
        case,
        target,
        dict(
            study="extension",
            site_receipt=site_sha,
            trial=trial_sha,
            physical=physical_sha,
            label_status=site_receipt["status"],
            verification=physical,
        ),
    )


def verify_case(case, target):
    """Require one unchanged start, calendar, original physical parameters and valid physical truth."""
    clock = CLOCK + 48 * np.arange(1, DAYS + 1)
    verify(
        int(case.state.clock) == CLOCK
        and target["obs"].shape == (DAYS, len(OBS))
        and np.isfinite(target["obs"]).all()
        and bool(np.all(target["carbon.valid"])),
        "48-year physical target",
    )
    np.testing.assert_array_equal(target["clock"], clock)
    np.testing.assert_array_equal(case.days.end_clock, clock)
    np.testing.assert_array_equal(case.days.new_year, np.arange(DAYS) % 365 == 0)
    bundle = case.origin["bundle"]
    verify(
        bundle["physics"] == long_panel.PHYSICS and bundle["start"]["initial_clock"] == CLOCK, "original native bundle"
    )
    verify(case.params.shape == (4,) and np.isfinite(case.params).all(), "original four parameters")
    np.testing.assert_array_equal(case.params, bundle["start"]["parameter_readback"])


def forecast(predictor, case):
    """The predictor sees only this native case and its unmodified physical parameters."""
    from jax.experimental.checkify import JaxRuntimeError

    wall, cpu = perf_counter(), process_time()
    try:
        end, fields, audit = predictor(case, case.params)
        obs = np.asarray(fields["obs"])
        verify(obs.shape == (DAYS, len(OBS)) and np.isfinite(obs).all(), "complete 48-year prediction")
        np.testing.assert_array_equal(fields["clock"], case.days.end_clock)
        verify(int(end.clock) == END_CLOCK and np.all(fields["carbon.valid"]), "prediction cursor and valid plant")
        # Both original backends audit with the rooted state. The initial compact column
        # has the same plant carbon and clock, so repeat that audit from the supplied case.
        repeated = daily_run.audit(fields, case.state, end)
        compare_metric(repeated, {k: audit[k] for k in repeated}, "prediction audit")
        final = package.flatten(dict(column=end))
        report = dict(status="ok", **audit, negative=signed_audit.negative_days(obs[:, 0], fields["clock"]))
    except (JaxRuntimeError, FloatingPointError, ValueError, AssertionError, KeyError, MemoryError) as exc:
        fields, final = None, None
        report = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
    report.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)
    return fields, final, report


def evaluate(case, target, predictors, dest):
    verify_case(case, target)
    dest.mkdir(parents=True, exist_ok=False)
    # Complete each autonomous attempt before its score is formed.
    outcomes = {}
    for backend in BACKENDS:
        path = dest / backend
        path.mkdir()
        fields, final, report = outcomes[backend] = forecast(predictors[backend], case)
        weak_directions.persist(path, "base", fields, final, report)
        write(path / "attempt.json", report)
        report["attempt_receipt"] = sha(path / "attempt.json")
    reference = package.save_npz(
        dest / "reference.npz", {"clock": target["clock"], "obs": target["obs"], "carbon.valid": target["carbon.valid"]}
    )
    record = {}
    for backend, (fields, final, report) in outcomes.items():
        if fields is not None:
            report["periods"] = periods(target["obs"], fields["obs"])
        record[backend] = report
    try:
        comparison = weak_directions.overlap(outcomes["strict"], outcomes["signed"])
    except (ValueError, AssertionError, KeyError) as exc:
        comparison = dict(status="verification_failed", passed=False, reason=f"{type(exc).__name__}: {exc}")
    successes = sum(r["status"] == "ok" for r in record.values())
    status = ("ok" if comparison.get("passed", False) else "overlap_failed") if successes == 2 else "model_failed"
    return dict(
        status=status,
        reference=reference,
        backends=record,
        comparison=comparison,
        parameters=np.asarray(case.params).tolist(),
    )


def means(sites, backend, selected):
    successes = {
        site: sites[site]["backends"][backend]["periods"]
        for site in selected
        if sites[site].get("backends", {}).get(backend, {}).get("status") == "ok"
    }
    failed = {
        site: sites[site].get("backends", {}).get(backend, {}).get("status", sites[site]["status"])
        for site in selected
        if site not in successes
    }
    windows = {}
    for key in WINDOWS:
        values = [r[key] for r in successes.values()]
        windows[key] = dict(
            T=float(np.mean([v["T"] for v in values])) if values else None,
            components={
                name: float(np.mean([v["components"][name] for v in values])) if values else None for name in OBS
            },
        )
    return dict(
        planned_sites=list(selected),
        successful_sites=list(successes),
        failed_sites=failed,
        n=len(successes),
        periods=windows,
    )


def summarize(sites):
    """Main eight site means never absorb the additional six-year site or physical failure."""
    verify(tuple(sites) == SITES, "all ten fixed site attempts")
    common = [s for s in MAIN if all(sites[s].get("backends", {}).get(k, {}).get("status") == "ok" for k in BACKENDS)]
    comparisons = [v["comparison"] for v in sites.values() if "comparison" in v]
    checked = [s for s in common if sites[s]["comparison"].get("passed", False)]
    return dict(
        planned=len(SITES),
        expected_physical_admitted=len(SITES) - 1,
        physically_admitted=sum(v.get("reference") is not None for v in sites.values()),
        site_status={s: v["status"] for s, v in sites.items()},
        main={backend: means(sites, backend, MAIN) for backend in BACKENDS},
        common_success=common,
        common_parity_passed=checked,
        common_means={backend: means(sites, backend, common) for backend in BACKENDS},
        comparison=dict(
            statuses=dict(Counter(c["status"] for c in comparisons)),
            overlap_passed=sum(c.get("passed", False) for c in comparisons),
            overlap_failed=sum(c["status"] == "overlap" and not c["passed"] for c in comparisons),
            maximum_overlap_error=max((c["max_abs"] for c in comparisons if c["status"] == "overlap"), default=None),
        ),
        additional={backend: means(sites, backend, (EXTRA,)) for backend in BACKENDS},
        original_physical_failure=sites[OLD_FAILURE]["physical"],
    )


def run(args):
    from .window_fit import verify_fit

    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    worktree = worktree_identity()
    verify(args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve(), "fixed physical data root")
    meta = verify_fit(args.root, args.fit)
    verify(
        meta["mode"] in ("short", "extended")
        and meta["completed"] == 730
        and meta["physics"] == long_panel.PHYSICS
        and meta["arms"] == list(weak_directions.FIT_ARMS),
        "matched final window fit",
    )
    admitted = {r["site"] for r in meta["roster"]["rows"] if r["status"] == "admitted"}
    years = {site: 24 if meta["mode"] == "extended" and site in MAIN else 6 for site in admitted}
    verify(meta["contract"]["years"] == years and len(admitted) == 29, "exact fixed training windows")
    ck = shared_assess.provenance(args.fit, 730, meta["roster"])
    old, new, manifests = frozen_references(args.root, meta["roster"])
    record = dict(
        **identity(args),
        format=1,
        source=scripts(SOURCES),
        protocol=sha(PROTOCOL),
        mode=meta["mode"],
        fit_path=str(args.fit.resolve()),
        fit=ck,
        training_windows=years,
        candidate=shared_assess.fingerprint(
            rooted_assess.Rooted.name, ck, long_panel.PHYSICS, scripts(rooted_assess.Rooted.sources)
        ),
        signed_candidate=shared_assess.fingerprint(
            "signed_rooted", ck, long_panel.PHYSICS, scripts(signed_audit.SOURCES)
        ),
        roster=meta["roster"],
        worktree=worktree,
        runtime=ident,
        sites={},
        physical=manifests,
        builds={},
        obs=OBS,
        windows=WINDOWS,
        score_floor=shared_score.FLOOR,
    )
    rooted = rooted_assess.Rooted(args.fit, ck)
    predictors = dict(strict=rooted, signed=weak_directions.Signed(rooted, record["builds"]))
    args.output.mkdir(parents=True, exist_ok=False)
    for site in SITES:
        role = "main" if site in MAIN else "additional" if site == EXTRA else "original_physical_failure"
        if site == OLD_FAILURE:
            entry = dict(status="physical_failed", physical=old[site])
        else:
            physical = None
            try:
                if site in old:
                    case, target, physical = old_input(args.root, site, old[site], ident)
                else:
                    row, receipt = new[site]
                    case, target, physical = new_input(args.root, row, receipt, manifests["extension_selection"], ident)
                entry = evaluate(case, target, predictors, args.output / site)
                entry["physical"] = physical
                del case, target
            except (ValueError, AssertionError, OSError, KeyError) as exc:
                entry = dict(status="verification_failed", reason=f"{type(exc).__name__}: {exc}")
                if physical is not None:
                    entry["physical"] = physical
        entry["role"] = role
        record["sites"][site] = entry
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        print(site, role, entry["status"], {k: v["status"] for k, v in entry.get("backends", {}).items()}, flush=True)
    verify(
        sha(args.fit / "run.json") == ck["report"]
        and record["source"] == scripts(SOURCES)
        and record["protocol"] == sha(PROTOCOL)
        and sha(args.root / OLD_LONG / "manifest.json") == manifests["original"]
        and sha(args.root / NEW_LONG / "long-ext.json") == manifests["extension"]
        and sha(args.root / NEW_LONG / "selection.json") == manifests["extension_selection"],
        "fit, physical reference or source changed",
    )
    record["summary"] = summarize(record["sites"])
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), mode=meta["mode"], group="train"))
    print(record["summary"], flush=True)


if __name__ == "__main__":
    run(args)
