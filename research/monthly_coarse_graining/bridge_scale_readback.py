"""Read-only C1 long and development forecast verification."""

from pathlib import Path
from time import perf_counter, process_time

from . import bridge_annual as annual
from . import bridge_eval as original
from . import bridge_expand_annual as prior_annual
from . import bridge_expand_readback as prior
from . import bridge_expand_time_report as prior_times
from . import bridge_expand_times as times
from . import bridge_scale_eval as scale
from . import weak_directions, window_review
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_water import scripts
from .spatial_evidence import close

LONG = scale.long
EARLY = ("input_verification_failed", "evaluation_failed", "control_blocked")


def review_sources():
    return scripts(
        ("bridge_scale_readback", "bridge_eval", "window_review", "bridge_expand_annual", "bridge_expand_time_report")
    )


def record_proof(folder, digest):
    folder = Path(folder).resolve()
    complete = read_json(folder / "complete.json")
    verify(complete["run"] == digest and sha(folder / "run.json") == digest, "C1 unchanged source report")
    return dict(path=str(folder), run=digest, seal=sha(folder / "complete.json"))


def legacy_assessment(root, seed, ident, kind):
    """Use the original sealed B15 independent summary, without fitting or forecasting."""
    _, evidence = prior.load_summary(root, seed, ident)
    folder = prior.assess.forecast_path(root, kind, seed)
    record, digest = weak_directions.complete_report(folder)
    dependencies = {Path(p).resolve(): h for p, h in evidence["proof"].items()}
    verify(
        digest == dependencies[folder.resolve()]
        and record["fit"] == evidence["fit"]
        and record["training_windows"] == evidence["training_windows"]
        and record["kind"] == kind
        and record["seed"] == seed,
        "C1 reused B15 prediction receipt",
    )
    independent = dict(
        **record_proof(evidence["path"], evidence["report"]),
        tables=evidence["tables"],
        table_paths={
            str(Path(evidence["path"]) / (k + ".tsv")): v for k, v in evidence["tables"].items() if v is not None
        },
        successful=evidence["successful"],
    )
    verify(independent["seal"] == evidence["receipt"], "unchanged B15 independent summary")
    return folder, record, digest, independent


def legacy_transfer(root, seed, ident, refs, original_record):
    """Use the old B15b independently checked site statuses as authoritative."""
    folder = root / times.TIMES / "report"
    report, report_digest = weak_directions.complete_report(folder)
    verify(
        read_json(folder / "complete.json") == dict(run=report_digest)
        and report["format"] == 1
        and report["status"] == "complete"
        and report["runtime"] == ident
        and report["source"] == prior_times.source_ids()
        and report["protocol"] == times.study.PROTOCOL
        and report["references"] == refs["seals"]
        and report["roster"] == refs["sites"],
        "C1 reused B15b independent report",
    )
    index, runs = prior_annual.report_index(folder, report, refs["sites"])
    historical_ck = original_record["historical_fit"]
    historical = read_json(
        prior.assess.original.historical_path(root, "fit", seed) / "run.json", historical_ck["report"]
    )
    forecast, record, _, proof = prior_annual.model_receipt(
        root, "expand", seed, ident, report, refs["sites"], runs["expand", seed], historical
    )
    verify(
        record["fit"] == original_record["fit"] and record["training_windows"] == original_record["training_windows"],
        "C1 shared m48x20 original and B15b final fit",
    )
    selected = {site: {b: index["expand", seed, b, site] for b in LONG.BACKENDS} for site in refs["sites"]}
    verify(
        all(
            int(r["training_years"]) == record["training_windows"][site]
            for site, rows in selected.items()
            for r in rows.values()
        ),
        "C1 sealed original B15b exposure",
    )
    evidence = dict(
        **record_proof(folder, report_digest),
        tables=report["tables"],
        table_paths={str(folder / "BRIDGE_EXPAND_TIMES_SITES.tsv"): report["tables"]["sites"]["sha"]},
        run_details=runs["expand", seed],
    )
    return forecast, record, proof["report"], selected, evidence


def suppress(entry, status, reason, review):
    """Keep attempt and raw outcome receipts, with no eligible period scores."""
    result = dict(entry, status=status, raw_status=entry["status"], readback=review, reason=reason)
    if "backends" in entry:
        result["backends"] = {
            b: dict(
                {k: v for k, v in saved.items() if k != "periods"},
                status=status,
                raw_status=saved["status"],
                readback=review,
                reason=reason,
                raw_reason=saved.get("reason"),
            )
            for b, saved in entry["backends"].items()
        }
    return result


def retain(entry, label):
    result = dict(entry, readback=label, raw_status=entry["status"])
    if "backends" in entry:
        result["backends"] = {
            b: dict(row, readback=label, raw_status=row["status"]) for b, row in entry["backends"].items()
        }
    return result


def verify_prior(entry, rows, outcomes=None):
    """Check B15b's sealed independent ledger against the original attempt receipts and score."""
    verify(set(rows) == set(LONG.BACKENDS), "B15b two-entry independent ledger")
    for b, row in rows.items():
        saved = entry.get("backends", {}).get(b, {})
        verify(row["raw_status"] == saved.get("status", entry["status"]), "B15b changed original attempt status")
        if row["status"] == "ok" or (row["status"] == "failed" and row["readback"] == "verified"):
            verify(
                saved["status"] == row["status"]
                and saved["attempt_receipt"] == row["attempt"]
                and saved.get("reason", "") == row["reason"],
                "B15b independently accepted attempt",
            )
            if row["status"] == "ok":
                verify(
                    saved["daily"] == row["daily"] and saved["final"] == row["final"] and "periods" in saved,
                    "B15b original daily and final archive receipts",
                )
                if outcomes is not None:
                    daily, _, _ = outcomes[b]
                    verify(daily is not None, "B15b independently verified success")
                    prior_annual.check_score(row, saved, saved["periods"], daily["obs"])
        else:
            verify(row["status"] != "ok" and row["reason"], "B15b independent failure")


def apply_prior(entry, checked, rows):
    """A prior independently failed forecast never acquires a score from the new readback."""
    updated = dict(checked, prior_readback={b: r["readback"] for b, r in rows.items()})
    if "backends" in entry:
        backends = {}
        for b, row in rows.items():
            saved = checked["backends"][b]
            if row["status"] != "ok" and saved["status"] != "readback_failed":
                saved = dict(
                    {k: v for k, v in saved.items() if k != "periods"},
                    status=row["status"],
                    raw_status=row["raw_status"],
                    prior_reason=row["reason"],
                    prior_readback=row["readback"],
                )
            backends[b] = dict(saved, prior_status=row["status"], prior_readback=row["readback"])
        updated["backends"] = backends
        if updated["status"] != "readback_failed" and any(
            r["status"] not in ("ok", "failed") for r in backends.values()
        ):
            updated.update(status="readback_failed", reason="retained original B15b independent failure")
    return updated


def reviewed_site(entry, load, folder, rehash, *, spec=None, prior_rows=None):
    """Independently check an existing autonomous prediction without producing a new trajectory."""
    status = entry["status"]
    if prior_rows is not None:
        verify_prior(entry, prior_rows)

    def finish(checked):
        return checked if prior_rows is None else apply_prior(entry, checked, prior_rows)

    if not rehash:
        return finish(retain(entry, "receipt_only"))
    early = status in EARLY or (status == "verification_failed" and "forecast_status" not in entry)
    if early:
        verify(entry.get("reason"), "unmarked C1 technical forecast failure")
        return finish(suppress(entry, status, entry["reason"], "not_scored"))
    if (
        prior_rows is not None
        and all(
            r["status"] != "ok" and not (r["status"] == "failed" and r["readback"] == "verified")
            for r in prior_rows.values()
        )
        and status != "physical_unavailable"
    ):
        return finish(retain(entry, "original_failure_retained"))
    physical_years = None
    try:
        case, target, physical = load()
        verify(close(entry["physical"], physical), "C1 prediction and original physical case differ")
        if status == "physical_unavailable":
            verify(
                case is None and target is None and spec is not None and not spec["physical_verified"],
                "C1 unexpected physical absence",
            )
            return finish(retain(entry, "verified_absence"))
        verify(
            case is not None
            and target is not None
            and status in ("ok", "model_failed", "overlap_failed", "verification_failed")
            and (spec is None or spec["physical_verified"]),
            "C1 forecast attempt availability",
        )
        physical_years = annual.annual_values(target["obs"]).tolist()
        outcomes = original.readback_site(case, target, times.prior_to_verification(entry), folder)
        if prior_rows is not None:
            verify_prior(entry, prior_rows, outcomes)
        result = (
            suppress(entry, status, entry["verification_reason"], "original_failure_retained")
            if status == "verification_failed"
            else retain(entry, "verified")
        )
    except times.ERRORS as exc:
        result = suppress(entry, "readback_failed", f"{type(exc).__name__}: {exc}", "failed")
    if physical_years is not None:
        result["physical_annual"] = physical_years
    return finish(result)


def original_sites(root, folder, record, ident, rehash):
    if rehash:
        old, new, physical = LONG.frozen_references(root, record["reference_roster"])
        verify(record["physical"] == physical, "C1 unchanged original long physical manifest")
    result = {}
    for site in LONG.SITES:
        entry = record["sites"][site]
        if site == LONG.OLD_FAILURE:
            verify(entry["status"] == "physical_failed", "C1 retained original physical failure")
            if rehash:
                verify(entry["physical"] == old[site], "C1 unchanged original physical failure")
            result[site] = retain(entry, "verified_absence" if rehash else "receipt_only")
        else:

            def load():
                if site in old:
                    return LONG.old_input(root, site, old[site], ident)
                return LONG.new_input(root, *new[site], physical["extension_selection"], ident)

            result[site] = reviewed_site(entry, load, folder / site, rehash)
    return result


def transfer_sites(root, folder, record, ident, refs, rehash, prior_index=None):
    nominal = refs["sites"]
    verify((record.get("transfer_roster") or record["roster"]) == nominal, "C1 original B1 and B15 time slots")
    verify(record["references"] == refs["seals"], "C1 original B1 and B15 release")
    result = {}
    for site, spec in nominal.items():
        entry = record["sites"][site]
        # B15b original per-site record predates C1's common role field.
        entry = dict(entry, role=spec["group"])
        result[site] = reviewed_site(
            entry,
            lambda: times.load_input(root, refs, site, ident),
            folder / site,
            rehash,
            spec=spec,
            prior_rows=None if prior_index is None else prior_index[site],
        )
    return result


def extra_sites(root, folder, record, ident, rehash):
    from . import bridge_scale_data

    return {
        site: reviewed_site(
            record["sites"][site],
            lambda: bridge_scale_data.load_input(root, site, ident),
            folder / site,
            rehash,
            spec=spec,
        )
        for site, spec in record["extra_roster"].items()
    }


def evidence(name, seed, kind, rehash, record, forecasts, independent, started):
    fit = record["fit"]
    sources = [record_proof(Path(record["fit_path"]), fit["report"]), *forecasts.values(), *independent.values()]
    return dict(
        name=name,
        seed=seed,
        kind=kind,
        rehash=rehash,
        fit=fit,
        fit_path=record["fit_path"],
        training_windows=record["training_windows"],
        starting=record.get("starting"),
        forecasts=forecasts,
        independent=independent,
        proof={p["path"]: p["run"] for p in sources},
        seals={p["path"]: p["seal"] for p in sources},
        review_source=review_sources(),
        readback_cpu_s=process_time() - started[0],
        readback_wall_s=perf_counter() - started[1],
    )


def forecast_proof(folder, digest, record):
    return dict(
        **record_proof(folder, digest),
        **{k: record.get(k) for k in ("cpu", "cpu_s", "wall_s", "peak_mib", "peak_private_mib", "git")},
    )


def check_proofs(result):
    for path, digest in result["proof"].items():
        verify(record_proof(path, digest)["seal"] == result["seals"][path], "changed C1 source seal")
    for report in result["independent"].values():
        verify(
            all(sha(Path(p)) == h for p, h in report.get("table_paths", {}).items()),
            "changed C1 reused independent table",
        )


def long_entries(root, name, seed, ident, kind, rehash=True):
    """Return all planned entries; rehash=False checks receipts without a new numerical readback."""
    started = process_time(), perf_counter()
    root = Path(root)
    verify(root.resolve() == scale.ROOT.resolve() and kind in ("original", "extra"), "C1 original or extra scope")
    independent = {}
    if name == "m48x20" and kind == "original":
        folder, record, digest, independent["b15"] = legacy_assessment(root, seed, ident, "long")
        refs = times.references(root, rehash=False)
        transfer_folder, transfer, transfer_digest, prior_index, independent["b15b"] = legacy_transfer(
            root, seed, ident, refs, record
        )
        entries = original_sites(root, folder, record, ident, rehash)
        entries.update(transfer_sites(root, transfer_folder, transfer, ident, refs, rehash, prior_index))
        forecasts = {
            "original": forecast_proof(folder, digest, record),
            "transfer": forecast_proof(transfer_folder, transfer_digest, transfer),
        }
        references = dict(original=record["physical"], transfer=transfer["references"])
    else:
        folder = scale.location(root, name, seed, kind)
        record, digest = scale.sealed(root, name, seed, kind, ident)
        forecasts = {kind: forecast_proof(folder, digest, record)}
        if kind == "original":
            refs = times.references(root, rehash=False)
            entries = original_sites(root, folder, record, ident, rehash)
            entries.update(transfer_sites(root, folder, record, ident, refs, rehash))
            references = dict(original=record["physical"], transfer=record["references"])
        else:
            entries = extra_sites(root, folder, record, ident, rehash)
            references = record["references"]
    verify(
        len(entries) == (26 if kind == "original" else 16) and (kind == "extra" or tuple(entries)[:10] == LONG.SITES),
        "C1 complete long prediction denominator",
    )
    result = evidence(name, seed, kind, rehash, record, forecasts, independent, started)
    result["references"] = references
    result["counts"] = {
        b: sum(e.get("backends", {}).get(b, {}).get("status") == "ok" for e in entries.values()) for b in LONG.BACKENDS
    }
    check_proofs(result)
    return entries, result


def validation(root, name, seed, ident, rehash=True):
    """Return the original three-choice development record after the original B15 readback checks."""
    started = process_time(), perf_counter()
    root = Path(root)
    verify(
        root.resolve() == scale.ROOT.resolve() and name in scale.MODELS and seed in scale.SEEDS, "C1 development scope"
    )
    independent = {}
    if name == "m48x20":
        folder, record, digest, independent["b15"] = legacy_assessment(root, seed, ident, "validation")
    else:
        folder = scale.location(root, name, seed, "validation")
        record, digest = scale.sealed(root, name, seed, "validation", ident)
    successful = None
    if rehash:
        successful = window_review.check_validation(root, folder, record, ident, {})
        if independent:
            verify(
                successful == independent["b15"]["successful"]["validation"], "unchanged B15 development readback count"
            )
    result = evidence(
        name,
        seed,
        "validation",
        rehash,
        record,
        {"validation": forecast_proof(folder, digest, record)},
        independent,
        started,
    )
    result["successful"] = successful
    check_proofs(result)
    return record, result
