"""Screen archived PFT14 annual comparisons without running the model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path, PurePosixPath

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from jax_orchidee.driver.paper_validation import annual_delta_passes  # noqa: E402
from jax_orchidee.runners.acceptance import KEY_MODEL_OUTPUTS, _series_statistics  # noqa: E402
from jax_orchidee.runners.multiyear import DIAGNOSTIC_HISTORY_FIELDS  # noqa: E402
from jax_orchidee.runners.run_identity import RESULT_PROTOCOL, write_json  # noqa: E402
from jax_orchidee.stomate.modelout import MODEL_OUTPUT_FIELD_NAMES  # noqa: E402

GROUPS = {
    "annual_reference_delta": KEY_MODEL_OUTPUTS,
    "annual_reference_field_delta": MODEL_OUTPUT_FIELD_NAMES,
    "annual_reference_diagnostic_delta": DIAGNOSTIC_HISTORY_FIELDS,
}
PAPER_GROUP = next(iter(GROUPS))
POLICY_LIMITS = (
    "scientific_atol", "scientific_rtol", "diagnostic_atol", "diagnostic_rtol",
    "max_normalized_bias", "max_normalized_rmse",
)
FINAL_RESULT = re.compile(r"(compiled|strict)_(\d{4})_(\d{4})\.json")
PARTIAL_RESULT = re.compile(r"multiyear_partial_through_(\d{4})\.json")
SHA256 = re.compile(r"[0-9a-f]{64}")


def read_json(path):
    content = path.read_bytes()
    payload = json.loads(content)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload, {"path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest()}


def read_policy(path):
    report, receipt = read_json(path)
    if report.get("result_protocol") != RESULT_PROTOCOL:
        raise ValueError(f"{path} must be a protocol {RESULT_PROTOCOL} acceptance shard or aggregate")
    policy = report["tolerance_policy"]
    if tuple(policy["scientific_key_outputs"]) != KEY_MODEL_OUTPUTS:
        raise ValueError(f"unexpected paper outputs in {path}")
    if any(not math.isfinite(policy[key]) or policy[key] < 0 for key in POLICY_LIMITS):
        raise ValueError(f"invalid tolerance in {path}")
    rows = {row["landpoint_id"]: row for row in report["results"]}
    if len(rows) != len(report["results"]):
        raise ValueError(f"duplicate sites in {path}")
    return report, policy, receipt, rows


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_run(path, report, receipt_rows, end_year):
    payload, artifact = read_json(path)
    partial_name = PARTIAL_RESULT.fullmatch(path.name)
    final_name = FINAL_RESULT.fullmatch(path.name)
    start = payload["start_year"]
    site = payload["landpoint_id"]
    identity = payload["run_identity"]
    source = identity["runtime"]["source_sha256"]
    if identity["version"] != 1 or not SHA256.fullmatch(source) or not SHA256.fullmatch(identity["common"]):
        raise ValueError(f"unidentified execution in {path}")
    if site not in receipt_rows:
        raise ValueError(f"site {site} is absent from the supplied acceptance receipt")

    checkpoint_state = None
    if partial_name and path.parent.name in ("compiled_checkpoints", "strict_checkpoints"):
        mode = path.parent.name.removesuffix("_checkpoints")
        site_dir = path.parent.parent
        through = payload["end_year"]
        end = end_year if end_year is not None else start + report["years"] - 1
        years = payload["year_summaries"]
        requested_end = through
        if through != int(partial_name[1]) or through > end:
            raise ValueError(f"partial summary has an inconsistent year in {path}")
        state = path.with_name(f"paper_driver_{through}_year_end_state.pkl")
        if not state.is_file():
            raise ValueError(f"missing paired year-end checkpoint {state}")
        checkpoint_state = {"path": str(state.resolve()), "sha256": file_sha256(state)}
        if checkpoint_state["sha256"] != payload["state_sha256"]:
            raise ValueError(f"summary and checkpoint digest differ in {path}")
    elif final_name:
        mode = final_name[1]
        site_dir = path.parent
        end = start + payload["requested_years"] - 1
        requested_end = end
        years = payload["years"]
        expected_options = ("on", 7, "on") if mode == "compiled" else ("off", 0, "off")
        actual_options = tuple(payload[key] for key in ("compiled_sechiba_day", "compiled_day_block_size", "use_static_jit_daily_carbon"))
        if (start, end) != (int(final_name[2]), int(final_name[3])) or actual_options != expected_options:
            raise ValueError(f"filename and recorded mode or year range differ in {path}")
        if end_year is not None and end_year != end:
            raise ValueError(f"requested end year differs from {path}")
    else:
        raise ValueError(f"use an acceptance result or a partial summary inside a mode checkpoint directory: {path}")

    if site_dir.name != site:
        raise ValueError(f"directory and recorded site differ in {path}")
    if "years" in report and (start, end) != (report["start_year"], report["start_year"] + report["years"] - 1):
        raise ValueError(f"year range in {path} differs from its shard receipt")
    if "initial_state" in report and final_name and payload["initial_state"] != report["initial_state"]:
        raise ValueError(f"initial state in {path} differs from its shard receipt")

    run = receipt_rows[site].get(f"{mode}_run") or {}
    batches = {
        mode_run["batch_identity"]
        for row in receipt_rows.values()
        if (mode_run := row.get(f"{mode}_run")) and mode_run.get("batch_identity")
    }
    if len(batches) > 1:
        raise ValueError(f"acceptance receipt contains differing {mode} batches")
    expected_batch = next(iter(batches), None)
    batch = identity.get("batch")
    if batch is not None and not SHA256.fullmatch(batch):
        raise ValueError(f"invalid batch digest in {path}")
    if final_name and not batch:
        raise ValueError(f"missing batch identity in {path}")
    if expected_batch and batch and expected_batch != batch:
        raise ValueError(f"result batch in {path} differs from its acceptance receipt")
    if run.get("output"):
        recorded = PurePosixPath(run["output"].replace("\\", "/"))
        if recorded.parts[-2:] != (site, f"{mode}_{start}_{end}.json"):
            raise ValueError(f"site, mode or year range differs from the receipt for {path}")
    if not start <= requested_end <= end or len(identity["years"]) != requested_end - start + 1:
        raise ValueError(f"year identities do not match the recorded interval in {path}")
    return {
        "artifact": artifact,
        "site": site,
        "mode": mode,
        "start_year": start,
        "end_year": end,
        "partial": bool(partial_name) or payload.get("ready_for_requested_years") is not True,
        "initial_source": identity["initial_source"],
        "source_sha256": source,
        "batch_identity": batch,
        "receipt_batch_identity": expected_batch,
        "batch_binding": "matched" if batch and expected_batch == batch else "unverified",
        "common_identity": identity["common"],
        "checkpoint_state": checkpoint_state,
        "years": years,
        "year_identities": dict(zip(range(start, requested_end + 1), identity["years"], strict=True)),
    }


def delta_comparisons(row, policy):
    missing = {}
    comparisons = []
    for group, expected_fields in GROUPS.items():
        values = row.get(group) or {}
        missing_fields = sorted(set(expected_fields) - values.keys())
        if missing_fields:
            missing[group] = missing_fields
        for field, delta in sorted(values.items()):
            actual, reference, absolute_error = (float(delta[key]) for key in ("jax", "reference", "abs_error"))
            if not all(math.isfinite(value) for value in (actual, reference, absolute_error)):
                missing.setdefault(group, []).append(field)
                continue
            if absolute_error != abs(actual - reference):
                raise ValueError(f"inconsistent reported absolute error in {row['year']} {group}/{field}")
            comparison = dict(year=row["year"], field=field, group=group, jax=actual, reference=reference,
                              signed_error=actual - reference, absolute_error=absolute_error)
            gates = ("diagnostic", "scientific") if group == PAPER_GROUP and field in KEY_MODEL_OUTPUTS else ("diagnostic",)
            for gate in gates:
                atol, rtol = policy[f"{gate}_atol"], policy[f"{gate}_rtol"]
                comparison[f"{gate}_limit"] = atol + rtol * abs(reference)
                comparison[f"{gate}_pass"] = annual_delta_passes({field: delta}, atol=atol, rtol=rtol)
            comparisons.append(comparison)
    return comparisons, missing


def event(year, failures, completed):
    prior = [previous for previous in completed if previous < year]
    latest = max(prior, default=None)
    return {
        "year": year,
        "failures": failures,
        "source_clock": completed[year]["source_clock"],
        "preceding_year": year - 1,
        "preceding_year_recorded_clock": completed.get(year - 1, {}).get("source_clock"),
        "latest_earlier_completed_year": latest,
        "latest_earlier_completed_clock": completed.get(latest, {}).get("source_clock"),
    }


def screen_run(run, policy):
    rows = run.pop("years")
    year_identities = run.pop("year_identities")
    completed = {}
    years = {}
    maxima = {}
    last_year = run["start_year"] - 1
    for row in rows:
        year = row["year"]
        if year <= last_year or year not in year_identities:
            raise ValueError(f"unordered, duplicate or unexpected year {year} in {run['artifact']['path']}")
        last_year = year
        if not (row["ready_for_requested_days"] is True and row["requested_days"] == row["closed_modelout_days"] == 365):
            continue
        clock = row["source_clock"]
        if not (
            clock
            and clock["calendar"] == "noleap"
            and math.isfinite(clock["date0"])
            and clock["dt"] == 1800
            and type(clock["first_istp"]) is int
            and type(clock["last_istp"]) is int
            and clock["first_istp"] > 0
            and clock["last_istp"] - clock["first_istp"] + 1 == 365 * 48
            and row["last_tstep"] == 365 * 48 - 1
        ):
            raise ValueError(f"invalid source clock for {run['site']} in {year}")
        if completed:
            previous_year = next(reversed(completed))
            previous_clock = completed[previous_year]["source_clock"]
            if (clock["date0"] != previous_clock["date0"]
                or clock["last_istp"] - previous_clock["last_istp"] != (year - previous_year) * 365 * 48):
                raise ValueError(f"inconsistent source clock for {run['site']} in {year}")
        completed[year] = row
        comparisons, missing = delta_comparisons(row, policy)
        for item in comparisons:
            key = f"{item['group']}/{item['field']}"
            if key not in maxima or item["absolute_error"] > maxima[key]["absolute_error"]:
                maxima[key] = item
        years[year] = {
            "source_clock": clock,
            "year_identity": year_identities[year],
            "missing_or_nonfinite_comparisons": missing,
            "scientific_exceedances": [item for item in comparisons if item.get("scientific_pass") is False],
            "diagnostic_exceedances": [item for item in comparisons if not item["diagnostic_pass"]],
        }

    missing_years = sorted(set(range(run["start_year"], run["end_year"] + 1)) - completed.keys())
    annual_complete = not (run["partial"] or missing_years
                           or any(PAPER_GROUP in row["missing_or_nonfinite_comparisons"] for row in years.values()))
    first_scientific = first_diagnostic = first_diagnostic_only = None
    for year, row in years.items():
        scientific = row["scientific_exceedances"]
        diagnostic = row["diagnostic_exceedances"]
        if scientific and first_scientific is None:
            first_scientific = event(year, scientific, completed)
        if diagnostic and first_diagnostic is None:
            first_diagnostic = event(year, diagnostic, completed)
        if diagnostic and not scientific and PAPER_GROUP not in row["missing_or_nonfinite_comparisons"] and first_diagnostic_only is None:
            first_diagnostic_only = event(year, diagnostic, completed)

    series = _series_statistics(list(completed.values())) if annual_complete else None
    if series is not None:
        for values in series.values():
            values["within_recorded_limits"] = (
                abs(values["normalized_bias"]) <= policy["max_normalized_bias"]
                and values["normalized_rmse"] <= policy["max_normalized_rmse"]
            )
    return run | {
        "missing_or_incomplete_years": missing_years,
        "paper_comparisons_complete": annual_complete,
        "first_recorded_scientific_exceedance": first_scientific,
        "first_recorded_diagnostic_exceedance": first_diagnostic,
        "first_recorded_diagnostic_only_year": first_diagnostic_only,
        "maximum_absolute_errors": maxima,
        "normalized_series": series,
        "years": years,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path, help="Protocol 2 aggregate.json or summary shard")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path instead of stdout")
    parser.add_argument("--end-year", type=int, help="Original requested final year for a partial result and aggregate")
    parser.add_argument("results", type=Path, nargs="+", help="Result JSON files from one batch and execution mode")
    args = parser.parse_args(argv)
    try:
        report, policy, policy_receipt, receipt_rows = read_policy(args.policy)
        if args.end_year is None and "years" not in report and any(PARTIAL_RESULT.fullmatch(path.name) for path in args.results):
            raise ValueError("--end-year is required for partial results with an aggregate policy")
        runs = [load_run(path, report, receipt_rows, args.end_year) for path in args.results]
        if len({run["site"] for run in runs}) != len(runs):
            raise ValueError("use one result per point in each report")
        for key in ("mode", "source_sha256", "start_year", "end_year", "initial_source"):
            if len({run[key] for run in runs}) != 1:
                raise ValueError(f"mixed {key} across input records")
        batches = {run["batch_identity"] for run in runs if run["batch_identity"]}
        if len(batches) > 1:
            raise ValueError("mixed batch identities across input records")
        if args.output and (args.output.suffix.lower() != ".json" or args.output.exists() or args.output.is_symlink()):
            raise ValueError("--output must be a new JSON path")
        screened = {
            "purpose": "offline annual screening",
            "acceptance_receipt": policy_receipt,
            "tolerance_policy": policy,
            "receipt_sites_without_input": sorted(receipt_rows.keys() - {run["site"] for run in runs}),
            "runs": [screen_run(run, policy) for run in runs],
        }
        if args.output:
            # Reserve the name so concurrently started screens cannot replace one another.
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.touch(exist_ok=False)
            try:
                write_json(args.output, screened)
            except BaseException:
                args.output.unlink(missing_ok=True)
                raise
        else:
            print(json.dumps(screened, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
