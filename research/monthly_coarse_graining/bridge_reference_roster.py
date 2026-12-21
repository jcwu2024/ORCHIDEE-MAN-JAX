"""Preselect four training-domain sites from sealed six-year weather only."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import compact_package, scale2_roster
from .compact_audit import check_file, read_json, sha
from .daily_fit import FIT_ARMS
from .delivery_capture import verify
from .expand_teacher import load_sealed, publish
from .fit_water import scripts

BASE = Path("outputs/research/monthly_coarse_graining")
OUTPUT = BASE / "bridge_644ca7bf/reference"
COHORT = BASE / "scaling_round1_3fed736e/cohorts"
CATALOG = BASE / "scaling_round2_dbca2c43/catalog"
PRIOR = BASE / "scaling_round2_dbca2c43/long_ext/long-ext.json"
PANEL = BASE / "shared_20261219/long_panel/manifest.json"
SHORT_SHA = "052ba3062e46b86aee33fe73e54865b3b3fca09cbdd8d286ce3f271a47ef43a7"
CATALOG_SHA = "785f91076007d76fe78678ecf19a6abd5626adff15b2ac3eee34387590ed298a"
TRAINING_SHA = "081dce59bb6f30b717c110ca8d818020347678afb816a6575751a1eb0582d238"
PRIOR_SHA = "007281550060e3abff9e7f4eee7131dc6d864710b0955b425e0af30a8d7b5008"
PANEL_SHA = "c73ac926d622388adb532e19753e8357fcd5fb7a2bead24f4c26953ba40b80ba"
EXCLUDED = ("083.0-113.0", "249.0-111.0")
COUNT = 4
TABLE = Path(__file__).with_name("BRIDGE_REFERENCE_CANDIDATES.tsv")


def short_index(root):
    """Bind the historical training roster without opening any target archive."""
    cohort, catalog = root / COHORT, root / CATALOG
    short = read_json(cohort / "run.json", SHORT_SHA)
    seals = read_json(cohort / "complete.json")
    verify(seals == dict(run=SHORT_SHA, cohorts=sha(cohort / "cohorts.tsv")), "six-year roster seal")
    recorded = read_json(catalog / "run.json", CATALOG_SHA)
    verify(
        read_json(catalog / "complete.json") == dict(run=CATALOG_SHA, table=TRAINING_SHA)
        and recorded["inputs"]["short"] == seals
        and recorded["groups"]["expanded"] == short["sets"]["expanded"]["ordered_sites"],
        "frozen training membership",
    )
    with check_file(catalog / "training.tsv", TRAINING_SHA).open(encoding="utf8", newline="") as stream:
        entries = list(csv.DictReader(stream, delimiter="\t"))
    six = {r["site"]: r for r in short["rows"] if r["status"] == "admitted"}
    extended = tuple(recorded["extended"])
    keys = {(r["site"], r["arm"], int(r["years"])) for r in entries}
    expected = {(s, a, y) for y, sites in [(6, six), (24, extended)] for s in sites for a in FIT_ARMS}
    verify(
        len(six) == len(short["sets"]["expanded"]["ordered_sites"]) == 58
        and set(six) == set(short["sets"]["expanded"]["ordered_sites"])
        and len(extended) == len(set(extended)) == 8
        and len(entries) == len(keys) == 330
        and keys == expected,
        "58 six-year sites and eight complete long anchors",
    )
    for r in entries:
        if r["years"] == "6":
            row = six[r["site"]]
            verify(
                (r["source"], r["case"], r["label"], r["report"])
                == (row["pool"], row["case"], row["arms"][r["arm"]], row["report"]),
                "short training receipt differs",
            )
    prior = read_json(root / PRIOR, PRIOR_SHA)
    panel = read_json(root / PANEL, PANEL_SHA)
    admitted = {r["site"] for r in prior["rows"] if r["status"] == "admitted"}
    original = {s for s, status in panel["primary_status"].items() if status == "pass"}
    verify(
        original | admitted == set(extended)
        and not (original & admitted)
        and panel["primary_status"][EXCLUDED[0]] == "warm-domain"
        and {r["site"] for r in prior["rows"] if r["status"] != "admitted"} == {EXCLUDED[1]}
        and set(extended) | set(EXCLUDED) <= set(six)
        and not set(extended) & set(EXCLUDED),
        "known long anchors and preserved exclusions",
    )
    return short, six, extended


def weather_row(root, short, row):
    site = row["site"]
    folder = root / short["roots"][row["pool"]] / row["folder"]
    partition = short["selections"]["original" if row["pool"] == "existing" else "expansion"]
    verify(folder.resolve().is_relative_to((root / BASE).resolve()), "training source path")
    labels = read_json(folder / "label-receipts" / f"{site}.json", row["receipt"])
    receipt = read_json(folder / "receipts" / f"{site}.json", row["case_receipt"])
    verify(
        labels["site"] == receipt["site"] == site
        and labels["group"] == receipt["group"] == "train"
        and labels["selection"] == receipt["selection_sha256"] == partition
        and labels["status"] == receipt["status"] == "admitted"
        and labels["case_receipt_sha256"] == row["case_receipt"]
        and labels["case_sha256"] == receipt["case_sha256"] == row["case"]
        and labels["run_sha256"] == row["report"]
        and tuple(labels["arms"]) == FIT_ARMS
        and labels["arms"] == row["arms"]
        and labels["days"] == scale2_roster.DAYS,
        "admitted six-year training receipts",
    )
    case_folder = folder / "cases" / site
    case = read_json(case_folder / "case.json", row["case"])
    met = read_json(case_folder / "weather/run.json", case["weather"])
    verify(
        case["bundle"]["site_code"] == site
        and case["bundle"]["start"]["initial_clock"] == scale2_roster.CLOCK
        and case["checks"] == receipt["checks"]
        and met["counts"] == [365] * 6
        and met["forcing"] == receipt["atmosphere_sha256"]
        and met["years"] == receipt["years"]
        and [r["year"] for r in met["years"]] == list(range(1963, 1969)),
        "six-year weather lineage",
    )
    data = compact_package.read_npz(case_folder / "weather/atmosphere.npz", met["forcing"])
    np.testing.assert_array_equal(
        data["istp"], scale2_roster.CLOCK + np.arange(1, scale2_roster.DAYS * 48 + 1).reshape(-1, 48)
    )
    np.testing.assert_array_equal(data["new_year"], np.arange(scale2_roster.DAYS) % 365 == 0)
    verify(not data["precip_snow"].any(), "admitted warm no-snow weather")
    return dict(
        site=site,
        pool=row["pool"],
        folder=folder.relative_to(root).as_posix(),
        partition=partition,
        values=scale2_roster.climate(data).tolist(),
        case=row["case"],
        case_receipt=row["case_receipt"],
        label_receipt=row["receipt"],
        initial=case["initial"],
        weather=case["weather"],
        atmosphere=met["forcing"],
        bundle=case["native_manifest"],
        label_run=row["report"],
        arms=row["arms"],
    )


def design(root):
    short, six, anchors = short_index(root)
    rows = {s: weather_row(root, short, r) for s, r in sorted(six.items()) if s not in EXCLUDED}
    values = {s: r["values"] for s, r in rows.items()}
    order, distance, mean, scale, standardized = scale2_roster.rank(values, anchors, COUNT)
    verify(len(rows) == 56 and len(rows) - len(anchors) == 48, "climate candidate population")
    for site, row in rows.items():
        row.update(
            role="anchor" if site in anchors else "candidate",
            rank=order.index(site) + 1 if site in order else 0,
            distance=distance.get(site),
            standardized=standardized[site].tolist(),
        )
    return dict(
        format=1,
        physics=scale2_roster.long_panel.PHYSICS,
        source=scripts(("bridge_reference_roster", "scale2_roster")),
        short_roster=SHORT_SHA,
        catalog=CATALOG_SHA,
        training=TRAINING_SHA,
        old_panel=PANEL_SHA,
        old_extension=PRIOR_SHA,
        features=list(scale2_roster.FEATURES),
        population_mean=mean.tolist(),
        population_sd=scale.tolist(),
        original_training_count=58,
        excluded=list(EXCLUDED),
        anchors=list(anchors),
        population=list(rows.values()),
        order=order,
        years=[1963, 2010],
        forecast_years=[1987, 2010],
    )


def table(plan):
    header = [
        "site",
        "role",
        "rank",
        "nearest_distance",
        "pool",
        *scale2_roster.FEATURES,
        *("z_" + f for f in scale2_roster.FEATURES),
        "atmosphere_sha256",
        "weather_receipt_sha256",
    ]
    lines = ["\t".join(header)]
    for row in plan["population"]:
        fields = [
            row["site"],
            row["role"],
            str(row["rank"]),
            "" if row["distance"] is None else format(row["distance"], ".12g"),
            row["pool"],
            *(format(v, ".12g") for v in row["values"] + row["standardized"]),
            row["atmosphere"],
            row["weather"],
        ]
        lines.append("\t".join(fields))
    return "\n".join(lines) + "\n"


def freeze(root):
    plan = design(root)
    if TABLE.exists():
        verify(TABLE.read_text(encoding="utf8") == table(plan), "preselected climate table changed")
    else:
        TABLE.write_text(table(plan), encoding="utf8", newline="\n")
    plan["table"] = sha(TABLE)
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    digest = publish(output, "selection", plan)
    return plan, digest


def plan_contract(output):
    plan, digest = load_sealed(output, "selection")
    verify(
        plan["source"] == scripts(("bridge_reference_roster", "scale2_roster"))
        and plan["table"] == sha(TABLE)
        and TABLE.read_text(encoding="utf8") == table(plan)
        and plan["physics"] == scale2_roster.long_panel.PHYSICS
        and len(plan["population"]) == 56
        and len(plan["anchors"]) == 8
        and plan["excluded"] == list(EXCLUDED)
        and len(plan["order"]) == len(set(plan["order"])) == COUNT,
        "sealed selection input and code",
    )
    selected = {r["site"]: r for r in plan["population"] if r["rank"]}
    rows = [selected[s] for s in plan["order"]]
    verify(
        set(selected) == set(plan["order"])
        and [r["rank"] for r in rows] == list(range(1, COUNT + 1))
        and all(r["role"] == "candidate" for r in rows),
        "frozen ranked reference sites",
    )
    return plan, digest, rows


if __name__ == "__main__":
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([6])
    root = args.root.resolve()
    verify(root == Path("E:/ORCHIDEE-MAN-JAX").resolve(), "bridge data root")
    plan, digest = freeze(root)
    print("Selection", digest, [(r["site"], r["distance"]) for r in plan["population"] if r["rank"]], flush=True)
