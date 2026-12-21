"""Reproduce the compact B1 results and work tables from sealed receipts."""

import argparse
import csv
import io
from pathlib import Path

from . import bridge_reference as bridge
from .delivery_capture import verify
from .expand_teacher import load_sealed

RESULTS = Path(__file__).with_name("BRIDGE_REFERENCE_RESULTS.tsv")
WORK = Path(__file__).with_name("BRIDGE_REFERENCE_WORK.tsv")
LEDGERS = ("live_gC", "npp_gC", "soil", "canopy", "evaporation", "energy")


def tables(output):
    _, selection, rows = bridge.plan_contract(output)
    report, digest = load_sealed(output, "reference")
    verify(bridge.summary(output, rows, selection) == report, "reference readback")
    results, work = [], []
    for r in report["rows"]:
        checks = r["checks"]
        weather, case, base = (checks.get(s, {}) for s in bridge.STAGES)
        endpoint = base["annual"][-1]["endpoint"] if "annual" in base else {}
        results.append(
            dict(
                rank=r["rank"],
                site=r["site"],
                status=r["status"],
                attempts=len(r["attempts"]),
                weather_samples=weather.get("samples"),
                weather_max_abs=weather.get("max_abs"),
                initial_samples=case.get("samples"),
                initial_max_abs=case.get("max_abs"),
                base_prefix_samples=base.get("prefix", {}).get("samples"),
                base_prefix_max_abs=base.get("prefix", {}).get("max_abs"),
                zero_gpp_prefix_mismatch=base.get("zero_gpp_gate", {}).get("mismatch"),
                clock=base.get("last_clock"),
                annual_count=len(base.get("annual", [])),
                zero_days=base.get("zero_days"),
                minimum_air_K=weather.get("minimum_air_K"),
                minimum_soil_K=base.get("minimum_soil_K"),
                **{k: base.get("closure", {}).get(k) for k in LEDGERS},
                endpoint_AGB=endpoint.get("AGB"),
                endpoint_BGB=endpoint.get("BGB"),
                **r["cost"],
                cost_complete=r["cost_complete"],
                site_sha256=r["receipt_sha256"],
                case_sha256=case.get("case"),
                daily_sha256=base.get("daily"),
                final_sha256=base.get("final"),
            )
        )
        for a in r["attempts"]:
            path = bridge.attempt_path(output, r, a["attempt"])
            trial, proof = load_sealed(path, "attempt")
            verify(proof == a["sha256"], "stage-work lineage")
            for stage in trial["stages"]:
                work.append(
                    dict(
                        site=r["site"],
                        rank=r["rank"],
                        attempt=a["attempt"],
                        cpu=trial["provenance"]["cpu"],
                        **{
                            k: stage.get(k)
                            for k in (
                                "stage",
                                "status",
                                "cpu_s",
                                "wall_s",
                                "peak_mib",
                                "returncode",
                                "artifact",
                            )
                        },
                    )
                )
    return results, work, digest


def write_or_check(path, rows, write):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = stream.getvalue()
    if write and not path.exists():
        path.write_text(text, newline="\n", encoding="utf8")
    verify(path.read_text(encoding="utf8") == text, f"changed table: {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--write-tables", action="store_true")
    args = parser.parse_args()
    results, work, digest = tables(args.root.resolve() / bridge.roster.OUTPUT)
    write_or_check(RESULTS, results, args.write_tables)
    write_or_check(WORK, work, args.write_tables)
    print("readback", len(results), len(work), digest)
