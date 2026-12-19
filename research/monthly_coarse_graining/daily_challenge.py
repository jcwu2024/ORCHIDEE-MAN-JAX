"""Audit frozen daily predictions against the 313 native ledger and prior spatial scores.

Run daily_run independently before this read-only comparison. No weights are fitted
or selected here; the three named checkpoints and all four sites are fixed.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import compact_audit as audit
from . import compact_score

MODELS = {"fit/Y3-s17": 300, "joint/Y3-s17": 200, "fit/Y3-s19-w32": 1500}
SITES = ("085", "229", "331")


def same_metrics(actual, recorded):
    """Require existing all-period scores to match recomputation, including zero counts."""
    audit.equal(set(actual), set(recorded), "score keys")
    for key, value in actual.items():
        if isinstance(value, dict):
            same_metrics(value, recorded[key])
        elif isinstance(value, float):
            audit.require(np.isclose(value, recorded[key], rtol=1e-12, atol=1e-12), f"score {key}")
        else:
            audit.equal(value, recorded[key], f"score {key}")


def model_receipt(folder, step):
    report = audit.read_json(folder / "run.json")
    ck = report["checkpoints"][str(step)]
    audit.check_file(folder / ck["file"], ck["sha"])
    return dict(report=audit.sha(folder / "run.json"), step=step, weights=ck["sha"], network=report["network"])


def native(folder, case_folder):
    """Validate input identity, annual ledger, continuation and carbon closure."""
    run = audit.read_json(folder / "run.json")
    case = audit.read_json(case_folder / "case.json")
    bundle = case["bundle"]
    audit.equal(bundle, run["manifest"], "native bundle")
    audit.match_identity(run, bundle, "native")
    audit.match_identity(case, bundle, "case")
    audit.equal(bundle["site_code"], "313", "challenge site")
    audit.equal(bundle["mode"], "control", "native control")
    audit.equal(run["contract"]["vcmax_scale"], 1.0, "native scale")
    audit.equal(run["contract"]["bundle"], case["native_manifest"], "bundle receipt")
    audit.check_bundle(audit.command_path(run, "--bundle"), case["native_manifest"], bundle)
    audit.check_file(case_folder / "used_run.def", bundle["deck"])
    audit.check_file(audit.command_path(case, "--root") / "configs/orchidee_man_250919.yaml", bundle["config"])
    audit.check_file(case_folder / "initial.npz", case["initial"])
    weather = audit.read_json(case_folder / "weather/run.json", case["weather"])
    audit.check_file(case_folder / "weather/atmosphere.npz", weather["forcing"])
    audit.equal(weather["counts"], [365, 365, 365], "weather schedule")
    initial = audit.npz(case_folder / "initial.npz", case["initial"])
    initial_carbon = float(initial["column.plant.carbon"][:12].sum())
    previous = bundle["start"]["checkpoint_sha256"]
    last_state = None
    last_carbon = initial_carbon
    data, receipts, closures = [], {}, {}
    for i, met in enumerate(weather["years"]):
        year = 1963 + i
        audit.equal(met["year"], year, "forcing year")
        dest = folder / str(year)
        rec = audit.read_json(dest / "year.json", run["years"][str(year)])
        audit.equal(rec["contract"], run["contract"], "annual contract")
        audit.equal(rec["year"], year, "native year")
        audit.equal(rec["days"], 365, "native days")
        audit.equal(rec["previous_sha256"], previous, "restart chain")
        if last_state is not None:
            audit.equal(rec["start_state"], last_state, "state chain")
        audit.equal(rec["initial_clock"], 35040 + i * 17520, "initial clock")
        audit.equal(rec["last_clock"], 52560 + i * 17520, "last clock")
        audit.equal(rec["parameters"], bundle["start"]["parameter_readback"], "parameters")
        audit.equal(rec["arjv"], float(initial["site.arjv"]), "ARJV")
        for key in ("forcing_sha256", "co2", "first_forcing"):
            audit.equal(rec[key], met[key], f"forcing {key}")
        audit.close(rec["previous_carbon"], last_carbon, "initial carbon")
        audit.check_file(dest / "final.pkl", rec["restart_sha256"])
        audit.check_file(dest / "used_run.def", bundle["deck"])
        values = audit.read_ledger(dest, rec)
        balance = audit.closure(values, last_carbon)
        audit.validate_closure(balance)
        audit.check_reported(balance, rec["closure"], "native closure")
        audit.check_reported(
            {k: float(values[:, audit.FIELDS.index(k)].sum()) for k in ("GPP", "NPP", "resp_maint", "resp_growth")},
            rec["sums"],
            "native sums",
        )
        audit.check_reported(
            {k: float(values[-1, audit.FIELDS.index(k)]) for k in ("AGB", "BGB", "biomass")},
            rec["endpoint"],
            "native endpoint",
        )
        previous, last_state, last_carbon = rec["restart_sha256"], rec["last_state"], float(values[-1, 6])
        data.append(values[:, :6])
        receipts[str(year)] = dict(year=run["years"][str(year)], daily=rec["daily_sha256"], restart=previous)
        closures[str(year)] = balance
    audit.equal(len(data), 3, "native year count")
    return (
        np.concatenate(data),
        initial_carbon,
        bundle,
        case,
        dict(run=audit.sha(folder / "run.json"), years=receipts, closure=closures),
    )


def existing(base, model, receipt):
    folder = base / "daily/scores/spatial" / model
    report = audit.read_json(folder / "run.json")
    audit.equal(report["fit"], receipt, "existing score weights")
    audit.equal(report["protocol"], "base", "spatial score protocol")
    audit.equal(set(report["sites"]), set(SITES), "spatial site set")
    result = {}
    for site in SITES:
        entry = report["sites"][site]
        row = entry["arms"]["base"]
        pred = audit.npz(folder / site / "base.npz", row["daily"])
        audit.npz(folder / site / "base-end.npz", row["final"])
        meta, ref_hash, ref, _ = compact_score.read(base / "spatial/physical" / site)
        audit.equal(ref_hash, row["reference"], "spatial reference receipt")
        audit.equal(meta["contract"]["mode"], "control", "spatial physical control")
        audit.equal(meta["origin"]["case"], entry["case"], "spatial case")
        audit.equal(meta["origin"]["initial"], entry["initial"], "spatial initial")
        audit.equal(meta["origin"]["weather"], entry["weather"], "spatial weather")
        audit.equal([meta["contract"]["parameters"][k] for k in audit.PARAMS], row["parameters"], "spatial parameters")
        audit.equal(entry["days"], 1095, "spatial duration")
        audit.exact_array(pred["clock"], ref["clock"], "spatial clocks")
        result[site] = compact_score.metrics(ref["obs"], pred["obs"])
        same_metrics(result[site], row["periods"]["all"])
    return dict(report=audit.sha(folder / "run.json"), sites=result)


def evaluate(base):
    case_folder = base / "spatial/cases/313"
    obs, initial_carbon, bundle, case, provenance = native(base / "spatial/native/313", case_folder)
    result = dict(
        protocol="fixed checkpoints; independent 313 prediction before native ledger comparison",
        source=audit.sha(Path(__file__)),
        native=provenance,
        models={},
    )
    for model, step in MODELS.items():
        receipt = model_receipt(base / "daily" / model, step)
        pred_folder = base / "daily/challenge/predictions" / model
        run, digest, fields, final = compact_score.read(pred_folder)
        audit.equal(run["fit"], receipt, "challenge weights")
        audit.equal(run["contract"]["mode"], "daily", "daily mode")
        audit.equal(run["contract"]["weights"], receipt["weights"], "contract weights")
        audit.equal(run["origin"]["bundle"], bundle, "challenge bundle")
        audit.equal(run["origin"]["case"], audit.sha(case_folder / "case.json"), "challenge case")
        audit.equal(run["origin"]["initial"], case["initial"], "challenge initial")
        audit.equal(run["origin"]["weather"], case["weather"], "challenge weather")
        weather = audit.read_json(case_folder / "weather/run.json", case["weather"])
        audit.equal(run["origin"]["forcing"], weather["forcing"], "challenge forcing")
        audit.match_identity(run, bundle, "challenge")
        audit.equal(run["cpu"], 4, "challenge CPU")
        audit.equal(run["backend"], "cpu", "challenge backend")
        audit.equal(run["environment"]["PJRT_NPROC"], "1", "challenge process count")
        audit.require(run["peak_mib"] < 1536, "challenge peak memory")
        audit.equal(run["multipliers"], [1.0] * 4, "challenge scales")
        audit.equal(
            [run["contract"]["parameters"][k] for k in audit.PARAMS],
            bundle["start"]["parameter_readback"],
            "challenge parameters",
        )
        audit.equal(
            (run["days"], run["initial_clock"], run["last_clock"], run["offset"]),
            (1095, 35040, 87600, 0),
            "challenge interval",
        )
        values = audit.compact_values(fields)
        balance = audit.closure(values, initial_carbon)
        audit.validate_closure(balance)
        audit.check_reported(balance, run["closure"], "challenge closure")
        audit.close(float(final["column.plant.carbon"][:12].sum()), values[-1, 6], "final live carbon")
        result["models"][model] = dict(
            fit=receipt,
            prediction=digest,
            closure=balance,
            peak_mib=run["peak_mib"],
            wall_s=run["wall_s"],
            challenge=dict(
                all=compact_score.metrics(obs, fields["obs"]),
                years={
                    str(1963 + i): compact_score.metrics(
                        obs[i * 365 : (i + 1) * 365], fields["obs"][i * 365 : (i + 1) * 365]
                    )
                    for i in range(3)
                },
            ),
            development=existing(base, model, receipt),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.compact)
    output = args.compact / "daily/challenge/summary.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(output)


if __name__ == "__main__":
    main()
