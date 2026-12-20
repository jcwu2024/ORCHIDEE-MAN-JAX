"""Preselect six new training-only long cases from the frozen six-year weather."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import archive_panel, compact_package, expand_selection, long_panel
from .compact_audit import read_json, sha
from .daily_fit import FIT_ARMS
from .delivery_capture import verify
from .fit_water import scripts

OLD = expand_selection.ORIGINAL
OUTPUT = expand_selection.BASE / "scaling_round2_dbca2c43/long_ext"
ANCHORS = ("021.0-111.0", "189.0-093.0", "313.0-079.0")
EXCLUDED_LONG = long_panel.SITES
COUNT = 6
LONG_YEARS = 48
LABEL_YEARS = 24
DAYS = 2190
CLOCK = 35040
MONTHS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
FEATURES = ("temperature_K", "temperature_month_sd_K", "rain_mm_year", "rain_month_daily_cv", "shortwave_Wm2")
TABLE = Path(__file__).with_name("SCALE2_LONG_CANDIDATES.tsv")


def climate(air):
    """Six-year no-leap climatology, from actual interpolated 30-minute forcing."""
    for key in ("temp_air", "precip_rain", "swdown"):
        array = air[key]
        verify(array.shape == (DAYS, 48) and array.dtype == np.float64 and np.isfinite(array).all(), key)
    t, rain, sw = (air[k].reshape(6, 365, 48) for k in ("temp_air", "precip_rain", "swdown"))
    verify(np.all(t > 273.15) and np.all(rain >= 0) and np.all(sw >= 0), "admitted warm weather")
    slices = np.split(np.arange(365), np.cumsum(MONTHS)[:-1])
    monthly_t = np.array([t[:, m, :].mean() for m in slices])
    # The native driver already multiplies precipitation rate by the half-hour duration.
    monthly_rain = np.array([rain[:, m, :].sum() / (6 * len(m)) for m in slices])
    mean_rain = monthly_rain.mean()
    verify(mean_rain > 0, "annual rain required for seasonal coefficient of variation")
    return np.array([t.mean(), monthly_t.std(), rain.sum() / 6.0, monthly_rain.std() / mean_rain, sw.mean()])


def rank(features, anchors, n):
    """Population z-scores; greedy furthest nearest-anchor/previous-pick distance."""
    sites = sorted(features)
    values = np.asarray([features[s] for s in sites], dtype=np.float64)
    verify(
        len(sites) == len(set(sites)) and len(anchors) == len(set(anchors)) and set(anchors) <= set(sites),
        "anchor identity",
    )
    verify(values.shape == (len(sites), len(FEATURES)) and np.isfinite(values).all(), "weather features")
    mean, scale = values.mean(0), values.std(0)
    verify(np.all(scale > 0) and 0 < n <= len(sites) - len(anchors), "nondegenerate climate sample")
    z = dict(zip(sites, (values - mean) / scale, strict=True))
    chosen, distances = list(anchors), {}
    pool = sorted(set(sites) - set(anchors))
    for _ in range(n):
        nearest = {site: min(float(np.linalg.norm(z[site] - z[other])) for other in chosen) for site in pool}
        # Sorted site order resolves exact distance ties reproducibly.
        site = max(pool, key=nearest.__getitem__)
        chosen.append(site)
        pool.remove(site)
        distances[site] = nearest[site]
    return chosen[len(anchors) :], distances, mean, scale, z


def source_row(folder, site, selection):
    """Use admitted training metadata only; do not open any response or target archive."""
    label_path = folder / "label-receipts" / f"{site}.json"
    label = read_json(label_path)
    verify(
        label["site"] == site and label["group"] == "train" and label["selection"] == selection,
        "original training receipt",
    )
    if label["status"] != "admitted":
        return None
    verify(label["days"] == DAYS and tuple(label["arms"]) == FIT_ARMS, "ordinary core label admission")
    receipt_path = folder / "receipts" / f"{site}.json"
    case_receipt = read_json(receipt_path, label["case_receipt_sha256"])
    verify(
        case_receipt["site"] == site
        and case_receipt["group"] == "train"
        and case_receipt["status"] == "admitted"
        and case_receipt["selection_sha256"] == selection
        and case_receipt["case_sha256"] == label["case_sha256"],
        "original case admission",
    )
    case_folder = folder / "cases" / site
    case = read_json(case_folder / "case.json", case_receipt["case_sha256"])
    verify(
        case["bundle"]["site_code"] == site
        and case["bundle"]["start"]["initial_clock"] == CLOCK
        and case["checks"] == case_receipt["checks"],
        "original physical metadata",
    )
    met = read_json(case_folder / "weather/run.json", case["weather"])
    verify(
        met["counts"] == [365] * 6
        and met["forcing"] == case_receipt["atmosphere_sha256"]
        and met["years"] == case_receipt["years"]
        and [r["year"] for r in met["years"]] == list(range(1963, 1969)),
        "weather provenance",
    )
    data = compact_package.read_npz(case_folder / "weather/atmosphere.npz", met["forcing"])
    np.testing.assert_array_equal(data["istp"], CLOCK + np.arange(1, DAYS * 48 + 1).reshape(DAYS, 48))
    np.testing.assert_array_equal(data["new_year"], np.arange(DAYS) % 365 == 0)
    verify(not data["precip_snow"].any(), "admitted warm no-snow weather")
    return dict(
        site=site,
        values=climate(data).tolist(),
        case=case_receipt["case_sha256"],
        case_receipt=sha(receipt_path),
        label_receipt=sha(label_path),
        initial=case["initial"],
        weather=case["weather"],
        atmosphere=met["forcing"],
        bundle=case["native_manifest"],
        label_run=label["run_sha256"],
        arms=label["arms"],
    )


def design(root):
    folder = root / OLD
    ordered, selection = archive_panel.selection(folder / "selection.json")
    verify(
        selection == expand_selection.ORIGINAL_SHA
        and sha(expand_selection.CANDIDATES) == expand_selection.CANDIDATES_SHA,
        "frozen core and table",
    )
    original = [site for site, group in ordered if group == "train"]
    with expand_selection.CANDIDATES.open(encoding="utf8", newline="") as stream:
        core = {r["site"] for r in csv.DictReader(stream, delimiter="\t") if r["pool"] == "existing"}
    rows = {}
    old_failed = []
    for site in original:
        r = source_row(folder, site, selection)
        if r is None:
            old_failed.append(site)
        else:
            rows[site] = r
    verify(
        set(rows) == core and len(rows) == 29 and len(old_failed) == 3 and set(EXCLUDED_LONG) <= core,
        "core29 original training only",
    )
    prior = root / expand_selection.BASE / "shared_20261219/long_panel/manifest.json"
    before = read_json(prior)
    verify(
        before["fixed_sites"] == list(EXCLUDED_LONG)
        and before["primary_attempted"] == 4
        and set(s for s, v in before["primary_status"].items() if v == "pass") == set(ANCHORS),
        "original long-run anchor admission",
    )
    pool = {site: r["values"] for site, r in rows.items() if site not in EXCLUDED_LONG or site in ANCHORS}
    order, distance, mean, scale, z = rank(pool, ANCHORS, COUNT)
    candidate = []
    for site in sorted(pool):
        row = rows[site]
        row.update(
            role="anchor" if site in ANCHORS else "candidate",
            rank=order.index(site) + 1 if site in order else 0,
            distance=distance.get(site),
            standardized=z[site].tolist(),
        )
        candidate.append(row)
    verify(len(candidate) == 28 and len(order) == 6 and not set(order) & set(EXCLUDED_LONG), "new long cohort")
    return dict(
        format=1,
        selection=selection,
        candidate_source=expand_selection.CANDIDATES_SHA,
        prior_long_manifest=sha(prior),
        physics=long_panel.PHYSICS,
        features=list(FEATURES),
        population_mean=mean.tolist(),
        population_sd=scale.tolist(),
        anchors=list(ANCHORS),
        previous_long_excluded=list(EXCLUDED_LONG),
        original_failed=old_failed,
        candidates=candidate,
        order=order,
        years=[1963, 2010],
        labels_years=[1963, 1986],
        forecast_years=[1987, 2010],
        source=scripts(("scale2_roster",)),
    )


def tsv(plan):
    rows = [
        [
            "site",
            "role",
            "rank",
            "nearest_distance",
            *FEATURES,
            *("z_" + f for f in FEATURES),
            "atmosphere_sha256",
            "weather_receipt_sha256",
        ]
    ]
    for r in plan["candidates"]:
        rows.append(
            [
                r["site"],
                r["role"],
                str(r["rank"]),
                "" if r["distance"] is None else format(r["distance"], ".12g"),
                *(format(v, ".12g") for v in [*r["values"], *r["standardized"]]),
                r["atmosphere"],
                r["weather"],
            ]
        )
    return "\n".join("\t".join(row) for row in rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--write-table", action="store_true")
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([6])
    plan = design(args.root.resolve())
    if args.write_table:
        verify(not TABLE.exists(), "candidate table already frozen")
        TABLE.write_text(tsv(plan), encoding="utf8", newline="\n")
    else:
        if TABLE.exists():
            verify(TABLE.read_text(encoding="utf8") == tsv(plan), "candidate table differs")
    print(
        "ranked",
        [(site, next(r["distance"] for r in plan["candidates"] if r["site"] == site)) for site in plan["order"]],
    )
