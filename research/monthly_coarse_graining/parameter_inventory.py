"""Read the original paper decks and frozen panel admission metadata only.

No model, checkpoints, forcing, scientific labels, metrics or model outputs
are loaded. Numerical ranks describe requested perturbations in fractional
parameter coordinates, rather than the response of a model to them.
"""

import argparse
import ast
import csv
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

PARAMETERS = (
    "VCMAX25__00014",
    "MAINT_RESP_SLOPE_C__00014",
    "ALLOC_MIN__00014",
    "RESIDENCE_TIME__00014",
    "ARJV__00014",
)
PFT = (
    "BRJV",
    "SLA",
    "SLA_MIN",
    "SLA_MAX",
    "LAI_MAX",
    "LEAFLIFE_TAB",
    "LEAFAGECRIT",
    "TAU_SAP",
    "TAU_FRUIT",
    "R0",
    "S0",
    "ALLOC_MAX",
    "DEMI_ALLOC",
    "ALLOC_AGR_ST",
    "ALLOC_AGR_PN",
    "EXT_COEFF",
    "ECUREUIL",
    "FRAC_GROWTHRESP",
    "MAINT_RESP_SLOPE_A",
    "MAINT_RESP_SLOPE_B",
    "HYDROL_HUMCSTE",
    "PERCENT_THROUGHFALL_PFT",
    "CM_ZERO_LEAF",
    "CM_ZERO_ROOT",
    "CM_ZERO_SAPABOVE",
    "CM_ZERO_SAPBELOW",
    "CM_ZERO_HEARTABOVE",
    "CM_ZERO_HEARTBELOW",
    "CM_ZERO_AGRSAPST",
    "CM_ZERO_AGRSAPPN",
    "CM_ZERO_AGRHRTST",
    "CM_ZERO_AGRHRTPN",
    "CM_ZERO_FRUIT",
    "CM_ZERO_CARBRES",
)
GLOBAL = (
    "F_FRUIT",
    "MIN_LTOLSR",
    "MAX_LTOLSR",
    "Z_NITROGEN",
    "NLIM_TREF",
    "NLIM_Q10",
    "TAU_HUM_WEEK",
    "TAU_TSOIL_MONTH",
    "TAU_SOILHUM_MONTH",
    "TAU_T2M_MONTH",
    "TAX_MAX",
    "MAINT_RESP_MIN_VMAX",
    "MAINT_RESP_COEFF",
    "CONTROL_SALINITY_MIN",
    "CONTROL_INUDATE_MIN",
    "AGB_AGR_VEN_ALL_ST",
    "AGB_AGR_VEN_ALL_PN",
    "H_AGR_MAX_ST",
    "H_AGR_MAX_PN",
    "WEIGHT_VEN_A",
    "WEIGHT_VEN_B",
    "DEN_MAN",
    "SECHIBA_QSINT",
    "ITIMETIDE",
)
SOIL = (
    "VWC_RESIDUAL",
    "VWC_SAT",
    "VWC_FC",
    "VWC_WP",
    "CWRR_N_VANGENUCHTEN",
    "CWRR_A_VANGENUCHTEN",
    "CWRR_KS",
    "WETNESS_TRANSPIR_MAX",
)
KEYS = (
    *PARAMETERS,
    *(f"{key}__00014" for key in PFT),
    *GLOBAL,
    *(f"{key}__{i:05d}" for key in SOIL for i in range(1, 13)),
)
CONFIG = (
    "STOMATE_OK_DGVM",
    "LPJ_GAP_CONST_MORT",
    "FIRE_DISABLE",
    "READ_SALINITY",
    "READ_TIDE",
    "TIDES",
    "HYDROL_CWRR",
    "SOILTYPE_CLASSIF",
    "O2_LIMIT",
    "PREF_SOIL_VEG__00014",
    "OK_LAIDEV__00014",
    "PHENO_TYPE__00014",
    "NATURAL__00014",
    "IS_TREE__00014",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_deck(path):
    result = {}
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.split("#", 1)[0].split("!", 1)[0]
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip().upper()] = value.strip()
    return result


def numeric(deck, key):
    value = deck.get(key)
    return float(value.replace("D", "E")) if value is not None else None


def station(row, deck, group):
    values = {key: numeric(deck, key) for key in KEYS}
    expected = np.asarray([float(row[f"p{i}"]) for i in range(2, 6)])
    np.testing.assert_allclose([values[key] for key in PARAMETERS[:4]], expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(values[PARAMETERS[4]], 100 / expected[0] + 0.875, atol=1e-10, rtol=0)
    return {"site": row["Igrid"], "group": group, **values, **{key: deck.get(key) for key in CONFIG}}


def original_deck(root, row):
    parent = root / row["Igrid"] / ("I" + row["Iite"])
    candidates = list(parent.glob("S" + row["Isim"] + "_*/run.def"))
    if len(candidates) != 1:
        raise ValueError(f"ambiguous original deck for {row['Igrid']}: {candidates}")
    return candidates[0]


def statistics(rows):
    columns = {}
    for key in KEYS:
        values = np.asarray([row[key] for row in rows if row[key] is not None])
        if values.size:
            columns[key] = {
                "n": int(values.size),
                "unique": int(len(np.unique(values))),
                "min": float(values.min()),
                "max": float(values.max()),
                "q05": float(np.quantile(values, 0.05)),
                "median": float(np.median(values)),
                "q95": float(np.quantile(values, 0.95)),
            }
    x = np.asarray([[row[key] for key in PARAMETERS] for row in rows])
    corr = np.corrcoef(x, rowvar=False)
    residual = x[:, 4] - (100 / x[:, 0] + 0.875)
    return {
        "n": len(rows),
        "columns": columns,
        "parameter_order": PARAMETERS,
        "pearson": corr.tolist(),
        "arjv_link_max_abs": float(abs(residual).max()),
        "configuration": {key: sorted({r[key] for r in rows if r[key] is not None}) for key in CONFIG},
    }


def arm_rank(source):
    # Python literals only, so importing the simulation package is unnecessary.
    tree = ast.parse((source / "daily_labels.py").read_text(encoding="utf8"))
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "ARMS"
    )
    arms = {
        ast.literal_eval(key): ((1.0,) * 4 if ast.literal_eval(key) == "base" else ast.literal_eval(value))
        for key, value in zip(assignment.value.keys, assignment.value.values, strict=True)
    }
    tree = ast.parse((source / "daily_fit.py").read_text(encoding="utf8"))
    fit = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "FIT_ARMS"
    )
    added = {
        "maint_minus": (1.0, 0.85, 1.0, 1.0),
        "maint_plus": (1.0, 1.15, 1.0, 1.0),
        "alloc_minus": (1.0, 1.0, 0.9, 1.0),
        "alloc_plus": (1.0, 1.0, 1.1, 1.0),
    }

    def rank(names, table):
        matrix = np.asarray([table[name] for name in names]) - 1
        singular = np.linalg.svd(matrix, compute_uv=False)
        return {
            "arms": list(names),
            "matrix": matrix.tolist(),
            "rank": int(np.linalg.matrix_rank(matrix)),
            "singular_values": singular.tolist(),
        }

    return {
        "train": rank(fit, arms),
        "all_current": rank(tuple(arms), arms),
        "proposed_minimum": rank((*fit, *added), arms | added),
        "added": added,
    }


def main(root, output):
    table = root / "fortran_run_scripts/paper_250919/tab_res_cali.csv"
    reference = root / "reference/OUT/orc_calibrate_250919_sen/arg2_1.0"
    panel = root / "outputs/research/monthly_coarse_graining/compact_20261219/panel"
    selection_path = panel / "selection.json"
    selection = json.loads(selection_path.read_bytes())["groups"]
    groups = {site: group for group, sites in selection.items() for site in sites}
    selection_sha = digest(selection_path)
    with table.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 669 or len({row["Igrid"] for row in rows}) != 669 or len(groups) != 56:
        raise ValueError("expected 669 independent sites and a 56-site frozen selection")
    baseline = []
    frozen = []
    for row in rows:
        site = row["Igrid"]
        path = original_deck(reference, row)
        original_sha = digest(path)
        baseline.append(
            station(row, read_deck(path), groups.get(site, "outside"))
            | {"deck_path": str(path.relative_to(root)), "deck_sha256": original_sha}
        )
        if site in groups:
            folder = panel / "bundles" / site
            manifest_path = folder / "manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            used = folder / "used_run.def"
            used_sha = digest(used)
            if (
                manifest["site_code"] != site
                or manifest["deck"] != used_sha
                or manifest["panel_selection"] != selection_sha
                or manifest["history"]["original_deck_sha256"] != original_sha
            ):
                raise ValueError(f"metadata provenance mismatch for {site}")
            record = station(row, read_deck(used), groups[site])
            np.testing.assert_allclose(
                manifest["start"]["parameter_readback"], [record[key] for key in PARAMETERS[:4]], atol=1e-10, rtol=0
            )
            frozen.append(
                record
                | {
                    "deck_path": str(used.relative_to(root)),
                    "deck_sha256": used_sha,
                    "manifest_sha256": digest(manifest_path),
                    "original_deck_sha256": original_sha,
                }
            )
    if len(frozen) != len(groups):
        raise ValueError("incomplete frozen panel")
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent
    summary = {
        "table_sha256": digest(table),
        "selection_sha256": selection_sha,
        "script_sha256": digest(Path(__file__)),
        "arms_source_sha256": digest(source / "daily_labels.py"),
        "fit_arms_source_sha256": digest(source / "daily_fit.py"),
        "python": sys.executable,
        "scope": "parameter metadata only; all original paper decks and selected bundle decks",
        "baseline_669": statistics(baseline),
        "panel_56": statistics(frozen),
        "groups": {group: statistics([row for row in frozen if row["group"] == group]) for group in selection},
        "arm_design": arm_rank(source),
    }
    (output / "parameter_statistics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    for name, records in (("baseline_deck_parameters.csv", baseline), ("frozen_panel_parameters.csv", frozen)):
        with (output / name).open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.output)
