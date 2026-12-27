"""Export the D9 training ledger, development denominators and receipt pins to a new portable folder.

No training or evaluation code imports this module. Only run once the last
pool, both references, the independent response checks and resource accounts
are closed. The external archive catalog has its own verification step.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import atlas_figure as figure
from . import atlas_plan as plan
from . import atlas_score as score
from . import teacher50_store as store
from .delivery_capture import sha, verify

COLUMNS = (
    "site soil batch provider evidence paired_strict audit made_input made_physical made_labels "
    "made_control made_cache made_index in_last attempts updates last_update specific_reason "
    "failure_year failure_doy negative_gpp negative_root train_batch_hash reason"
).split()
FIELDS = (
    "mae bias early_mae late_mae late_bias opening_bias end_true end_pred end_bias end_abs end_low "
    "net1_mae net5_mae late_net_true late_net_pred late_net_bias late_net_abs late_net_low"
).split()


def groups(report):
    """Keep every reference / entrance / denominator, including empty ones."""
    for ref in score.REFERENCES:
        for mode in score.MODES:
            g = report[ref][mode]
            for name, model in g["models"].items():
                for pool in ("own", "joint"):
                    n = model["paired"] if pool == "own" else len(g["common"])
                    verify(
                        0 <= n <= model["paired"] <= min(model["success"], g["with_reference"])
                        and max(model["success"], g["with_reference"]) <= g["total"]
                        and model["success"] + sum(model["failed"].values()) == g["total"]
                        and bool(n) == bool(model[pool]),
                        "development denominators",
                    )
                    for stock in score.scoring.STOCK:
                        row = dict(
                            reference=ref,
                            mode=mode,
                            model=name,
                            cohort=pool,
                            stock=stock,
                            assigned=g["total"],
                            reference_available=g["with_reference"],
                            forecast_success=model["success"],
                            evaluated=n,
                        )
                        row.update({k: model[pool][f"{k}_{stock}"] if n else "" for k in FIELDS})
                        if n:
                            np.testing.assert_allclose(
                                [row["end_pred"] - row["end_true"], row["end_bias"] - row["opening_bias"]],
                                [row["end_bias"], row["late_net_bias"]],
                                atol=1e-10,
                                rtol=0,
                            )
                            for k in ("end_low", "late_net_low"):
                                count = row[k] * n
                                verify(0 <= count <= n and abs(round(count) - count) < 1e-8, "low count")
                                row[k] = round(count)
                        for k in ("end_low", "late_net_low"):
                            row[k + "_n"] = row.pop(k)
                        yield row


def checked(path, token):
    obj, _ = store.sealed(path, token)
    verify(obj["protocol"] == plan.PROTOCOL and obj["physics"] == plan.meta.TREE, "wrong campaign")
    if "split" in obj:
        verify(obj["split"] == plan.SPLIT_SHA, "different split")
    return obj


def check_artifacts(folder, kind, files):
    """Sensitivity seals use table stems. Figure seals use literal filenames."""
    if kind == "sensitivity":
        verify(set(files) == {"short", "windows", "events"}, "sensitivity table list")
        files = {name + ".tsv": pin for name, pin in files.items()}
    else:
        verify(kind == "figures" and files, "figure list")
    for name, pin in files.items():
        verify(Path(name).name == name and sha((folder / name).read_bytes()) == pin, "artifact bytes")


def table(destination, rows):
    lines = list(rows)
    verify(lines, "empty export")
    with destination.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(lines[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    return sha(destination.read_bytes())


def export(a):
    home = a.root / score.data.OUT
    result, seen = figure.load(a)
    suffix = f"{score.roll.name(a.epoch)}-{a.version:02}"
    figure_version = a.version if a.figure_version is None else a.figure_version
    verify(1 <= figure_version <= 99, "figure version")
    model = result["models"][-1]
    fit = model["release"]
    folders = dict(
        ledger=home / "ledger" / a.label,
        scores=home / "scores" / f"{model['name']}-{a.run:02}",
        dataset=home / "dataset" / f"epoch-{a.epoch:03}-{a.version:02}",
        figures=home / "figures" / f"{model['name']}-{figure_version:02}",
        strata=home / "strata" / suffix,
        sensitivity=home / "sensitivity" / suffix,
        accounting=home / "accounting/slurm-01",
    )
    pins = {"ledger": a.ledger, "scores": a.score}
    for key in ("dataset", "figures", "strata", "sensitivity", "accounting"):
        pins[key] = getattr(a, key)
    data = {k: checked(v, pins[k]) for k, v in folders.items()}
    book, inputs = data["ledger"], data["dataset"]
    verify(
        book["endpoint"] == inputs["fit"] == fit == book["runs"][-1]["final"]
        and data["sensitivity"]["model"] == model
        and inputs["epoch"] == a.epoch
        and data["accounting"]["summary"]["tasks"] == 40
        and not data["accounting"]["summary"]["missing"]
        and book["available"] == book["summary"]["pool"] == inputs["samples"],
        "incomplete endpoint",
    )
    for k in ("figures", "strata"):
        verify(data[k]["ledger"] == a.ledger and data[k]["score"] == a.score, "different pairing")
    for k in ("figures", "sensitivity"):
        check_artifacts(folders[k], k, data[k]["files"])
    for k, name in (("dataset", "members.tsv"), ("accounting", "tasks.tsv")):
        verify(sha((folders[k] / name).read_bytes()) == data[k]["table"], "changed inventory")
    with (folders["ledger"] / "training.tsv").open(encoding="utf8") as f:
        rows = [{k: r[k] for k in COLUMNS} for r in csv.DictReader(f, delimiter="\t")]
    final = {r["site"]: r["train_batch_hash"] for r in rows if int(r["in_last"])}
    verify(len(final) == inputs["samples"] and seen <= final.keys(), "missing station")
    with (folders["dataset"] / "members.tsv").open(encoding="utf8") as f:
        tensors = [(r["site"], r["tensor"]) for r in csv.DictReader(f, delimiter="\t")]
    verify(set(tensors) == set(final.items()) and len(tensors) == inputs["files"], "wrong training tensor")
    summaries = list(groups(result["report"]))
    verify(len(summaries) == 48, "three models, two references, modes, cohorts and stocks")
    a.output.mkdir(parents=True, exist_ok=False)
    tables = {"ATLAS_TRAINING.tsv": rows, "ATLAS_GROUPS.tsv": summaries}
    stamps = {k: table(a.output / k, v) for k, v in tables.items()}
    manifest = dict(
        protocol=plan.PROTOCOL,
        split=plan.SPLIT_SHA,
        physics=plan.meta.TREE,
        campaign=plan.NAME,
        sources={p.name: sha(p.read_bytes()) for p in sorted(plan.HERE.glob("atlas_*.py"))},
        pins={folders[k].relative_to(home).as_posix(): v for k, v in pins.items()},
        tables=stamps,
        models=result["models"],
        epochs=book["runs"],
        supply=book["supply"],
        files=inputs["files"],
        bytes=inputs["bytes"],
        accounting=data["accounting"]["summary"],
    )
    dest = a.output / "ATLAS_MANIFEST.json"
    with dest.open("x", encoding="utf8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(dest, sha(dest.read_bytes()), stamps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("ledger", "score", "dataset", "figures", "strata", "sensitivity", "accounting"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--label", default="final")
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--figure-version", type=int, help="separate revision for layout-only changes")
    export(parser.parse_args())
