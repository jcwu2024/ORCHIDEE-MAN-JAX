"""Existing forecasts and physical references for an audit of four final parameter Jacobians."""

from pathlib import Path

import numpy as np

from . import (
    architecture_fit,
    architecture_predict,
    capacity_fit,
    compact_package,
    daily_labels,
    independent_response,
    network_comparison,
    panel_directions,
    rooted_boundary,
    scale_base_weak,
    shared_assess,
    shared_data,
    spatial_evidence,
    weak_directions,
    window_assess,
    window_long,
    window_review,
)
from . import (
    training_replay as replay,
)
from .compact_audit import sha
from .delivery_capture import verify

PLAN = Path(__file__).with_name("FORECAST_PROTOCOL.md")
PROTOCOL = "b8103b9540253d74c75a522da3d9178bcf3ba92f4a24b33e039386398f5b75be"
BASE = window_long.BASE / "forecast_c5bbd43a"
FAMILIES = network_comparison.FAMILIES
COHORTS = ("validation", "weak")
SOURCES = tuple(dict.fromkeys(network_comparison.SOURCES + ("forecast_inputs",)))


def paths(root, family):
    verify(family in FAMILIES, "unregistered network")
    if family == "m48":
        base, sub = window_review.locations(root, "expanded", "short")
    else:
        base = root / (capacity_fit.BASE if family == "m96" else architecture_fit.BASE / family)
        sub = Path("expanded/short")
    return {k: base / k / sub for k in ("fit", *COHORTS)}


def expected(family):
    verify(family in FAMILIES, "unknown family")
    if family in ("m48", "m96"):
        return dict(seed=17, width=24, memory=48 if family == "m48" else 96)
    return architecture_predict.config(family)


def verify_meta(family, meta):
    verify(
        meta["network"] == expected(family)
        and meta["parameters"] == network_comparison.SIZE[family]
        and meta["task"] == "expanded"
        and meta["mode"] == "short"
        and meta["completed"] == 1450
        and meta["starting"]["step"] == 2900
        and meta["physics"] == replay.PHYSICS
        and meta["roster"]["group"] == "train"
        and len(meta["contract"]["years"]) == 58
        and set(meta["contract"]["years"].values()) == {6},
        "wrong network, seed, step or training scope",
    )


def load(root, ident, family):
    """Require all the original single-seed summaries and their own first-pass audits."""
    verify(sha(PLAN) == PROTOCOL, "changed gradient protocol")
    reports, diagnostics, receipts = network_comparison.load_all(root, ident)
    tag = family + "_expanded_short"
    label = "expanded_short" if family == "m48" else tag
    report = reports[family]
    folders = paths(root, family)
    records = {}
    for name, folder in folders.items():
        r, digest = weak_directions.complete_report(folder)
        verify(
            digest == report["resources"][label + "_" + name]["report"]
            and r["runtime"] == ident
            and r["physics"] == replay.PHYSICS,
            "changed training or forecast provenance",
        )
        receipts[str(folder)] = digest
        records[name] = r
    meta = records["fit"]
    verify_meta(family, meta)
    folder = folders["fit"]
    loader = rooted_boundary if family in ("m48", "m96") else architecture_predict
    p, norm, ck = loader.load_fit(folder)
    verify(
        ck
        == shared_assess.provenance(folder, None, meta["roster"])
        == records["validation"]["fit"]
        == records["weak"]["signed_candidate"]["fit"]
        and ck["weights"] == report["training"][label]["weights"],
        "changed weights",
    )
    references = network_comparison.choice_rows(*diagnostics[family], family)
    choices = {(r["site"], r["target"]): r for r in references if r["model"] == tag and r["backend"] == "signed"}
    return p, norm, ck, records, folders, receipts, choices


def roster(root, records):
    panel = root / window_long.PANEL
    dev = shared_data.roster(panel, "validation")
    compact, directions, train, entries, proof = scale_base_weak.inputs(root)
    verify(
        records["validation"]["roster"] == dev
        and train == records["weak"]["roster"]
        and records["weak"]["inputs"] == proof
        and compact / "panel" == panel,
        "changed development or training prefix",
    )
    result = {}
    for group, rows in (("validation", [(row, row) for row in dev["rows"]]), ("weak", entries)):
        items = {row["site"]: (entry, row) for entry, row in rows}
        verify(
            len(items) == 8
            and sum(e["status"] == "admitted" for e, _ in items.values()) == 7
            and list(items) == list(records[group]["sites"]),
            "changed site order or reference denominator",
        )
        result[group] = items
    verify(not result["validation"].keys() & result["weak"].keys(), "overlapping groups")
    return panel, compact, directions, result


def forecasts(group, path, entry, case):
    """Recheck daily values, terminal states and clocks from the original signed trajectories."""
    verify(group in COHORTS and entry["status"] == "physically_admitted", "wrong or failed forecast slot")
    if group == "validation":
        attempts = entry["signed"]["arms"]
        strict = entry["strict"]["arms"]
        verify(entry["origin"] == case.origin and tuple(attempts) == window_assess.ARMS, "changed development case")
    else:
        attempts = {k: v["signed"] for k, v in entry["arms"].items()}
        strict = {k: v["strict"] for k, v in entry["arms"].items()}
        verify(
            entry["case"] == case.origin["case"]
            and entry["initial"] == case.origin["initial"]
            and entry["forcing"] == case.origin["forcing"]
            and set(attempts) == set(independent_response.ARM_NAMES),
            "changed training prefix or input",
        )
    states = {k: dict(strict=strict[k]["status"], signed=v["status"]) for k, v in attempts.items()}
    arrays = {}
    for arm, row in attempts.items():
        fields, _, _ = window_review.prediction(path / "signed", arm, row, case, "signed")
        if fields is not None:
            arrays[arm] = fields
    return arrays, states


def labels(group, paths, source, entry, row, case, record):
    """Retrieve already-scored physical arrays after checking the autonomous baseline."""
    panel, compact, directions = source
    if group == "validation":
        actual, proof = window_assess.reference(panel, row, case, replay.PHYSICS)
        for arm in window_assess.ARMS:
            params = case.params * np.asarray(daily_labels.ARMS[arm])
            np.testing.assert_array_equal(params, record["signed"]["arms"][arm]["parameters"])
    else:
        verify(group == "weak", "unknown audit cohort")
        actual, config, proof = independent_response.read_labels(compact, directions, entry, case, row)
        verify(spatial_evidence.close(record["configuration"], config), "changed single-parameter interventions")
        response = compact_package.read_npz(
            paths["weak"] / row["site"] / "signed-response.npz", record["signed"]["archive"]
        )
        for arm, values in actual.items():
            np.testing.assert_array_equal(response["physical.daily." + arm], values)
            if arm not in panel_directions.LINKED:
                verify(float(config[arm]["arjv"]) == float(case.site.arjv), "unexpected ARJV change")
    verify(spatial_evidence.close(record["reference"], proof), "changed physical reference")
    return actual
