"""Build a self-contained, read-only station viewer from the certified physical tables.

No network data, training targets, state arrays or learned inputs are embedded.
Annual values are rendered without rounding before differences are taken.
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import anchors, certify, evidence, inspection, ledger, outliers
from . import inventory as inv

KEYS = """site longitude latitude usda role status paper_annual paper_points paper_series paper_first_fail
paper_full_annual full_fields full_strict daily_ok daily_over bad_full_boundary zero_flips sign_flips
simultaneous_strict simultaneous_d7 needs_driver_resolution first_day_failed_years aux_weather_mismatch_years first_reason first_year
first_day from_k to_k first_step stop_value leaf_after stop_gpp neg zero dry_days hydro_steps thermal_steps
surface_steps rain_mm_yr raw_min_K min_soil_K max_soil max_energy max_live_gC max_npp_gC
full_daily_max_GPP full_daily_max_NPP compact_host full_host reader_evidence paper_end_delta_AGB
paper_end_delta_BGB end_AGB end_BGB net_1996_2010_AGB net_1996_2010_BGB current_net15_AGB
current_net15_BGB growth_2010_AGB growth_2010_BGB current_peak_inc_AGB current_peak_inc_BGB
paper_increment2010_delta_AGB paper_increment2010_delta_BGB""".split()
TAGS = ("compact", "paper", "full")
MODES = ("mean_AGB", "mean_BGB", "mean_GPP", "mean_NPP", "end_AGB", "end_BGB")


def curve(years, model):
    if not years[0][model + "_mean_AGB"]:
        verify(all(not y[model + "_" + key] for y in years for key in MODES), "partial history")
        return None
    values = []
    for key in MODES:
        v = [y[model + "_" + key] for y in years]
        first = 48 if model == "paper" and key.startswith("end") else 0
        verify(len(v) == 50 and not any(v[:first]) and all(v[first:]), "calendar")
        x = [float(z) if z else None for z in v]
        verify(all(math.isfinite(z) for z in x[first:]), "incomplete trace")
        values.append(x)
    return values


def station(r, years):
    verify(re.fullmatch(r"\d{3}\.0-\d{3}\.0", r["site"]), "identifier")
    verify(
        r["training_authorized"] == r["gradient_authorized"] == r["certified_50y_supervision"] == "False",
        "not for release",
    )
    if r["role"] == "test":
        verify(r["full_fields"] == "0" and not r["paper_C108"], "no historical comparison in sealed role")
        verify(
            not any(value for y in years for k, value in y.items() if k.startswith(("full_", "C108_"))),
            "unexpected reference data in sealed role",
        )
    v = {k: r.get(k, "") for k in KEYS}
    v.update(
        action=inspection.operating(r),
        cause=outliers.CAUSE.get(r["first_reason"], r["first_reason"]),
        plots=[curve(years, k) for k in TAGS],
    )
    verify(
        v["plots"][1]
        and bool(v["plots"][0]) == (v["status"] == "completed")
        and bool(v["plots"][2]) == (v["full_fields"] != "0"),
        "trajectory coverage",
    )
    return v


def reconstructed(rows, data):
    """Expose derived end stocks only in a separate, provenance-aware net-change panel."""
    pairs = {}
    for x in rows:
        if x["origin"] == "original":
            continue
        s = x["site"]
        y = int(x["year"])
        verify(s in data and data[s]["role"] == x["role"] and x["role"] in ("train", "dev"), "anchor scope")
        verify(
            x["origin"] == "reconstructed" and 1961 <= y <= 2008 and int(x["k"]) == 17520 * (y - 1960), "anchor time"
        )
        a = pairs.setdefault((s, y), {})
        key = x["stock"]
        verify(key in ("AGB", "BGB") and key not in a and math.isfinite(float(x["reference"])), "anchor value")
        a[key] = float(x["reference"])
    for (s, y), a in pairs.items():
        verify(len(a) == 2, "missing organ")
        data[s].setdefault("reconstructed", {})[str(y)] = [a["AGB"], a["BGB"]]
    return len(pairs)


def add_references(source, data, parent, final):
    proof = source / "rebuilt.json"
    if not proof.is_file():
        verify(not final, "rebuild endpoint evidence before generating the final viewer")
        return 0
    p = json.loads(proof.read_bytes())
    verify(
        p["plan"] == inv.PLAN
        and p["parent"] == parent
        and p["input"] == anchors.PIN
        and p["final"] == final
        and not (p["training"] or p["release"]),
        "native parent",
    )
    records = certify.table(inv.pinned(source / "rebuilt-ends.tsv", p["files"]["rebuilt-ends"]))
    count = reconstructed(records, data)
    verify(
        count == p["rebuilt_years"] == 305 and sum("reconstructed" in row for row in data.values()) == 20,
        "anchor coverage",
    )
    return count


def run(source, dest):
    h = json.loads((source / "summary.json").read_bytes())
    raw = inv.pinned(source / "stations-669.tsv", h["files"]["stations-669.tsv"])
    rows = certify.keyed(certify.table(raw))
    verify(len(rows) == 669 and h["plan"] == inv.PLAN and not h["train"] and not h["release"], "coverage")
    data = {}
    for role in ledger.ROLES:
        name = role + "-years.tsv.gz"
        years = inspection.stations(inv.pinned(source / name, h["files"][name]), role)
        for s, seq in years.items():
            verify(
                s not in data and role == rows[s]["role"] and [int(t["year"]) for t in seq] == list(range(1961, 2011)),
                "row",
            )
            data[s] = station(rows[s], seq)
    verify(set(rows) == set(data), "lost station")
    support = add_references(source, data, sha(raw), h["final"])
    stats = h["decisions"]
    page = dict(
        stations=[data[s] for s in sorted(data)],
        status=stats["status"],
        final=h["final"],
        complete=stats["paper_compared"],
        paper=stats["paper_pass"],
        strict=stats["counts"]["strict"],
        aligned=stats["counts"]["n_same_input"],
        rebuilt_years=support,
        ten=stats["full_strict_compared"],
        candidate=inv.RC,
        source=sha(raw),
    )
    body = json.dumps(page, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    source_file = Path(__file__).with_name("stations.html")
    markup = source_file.read_text("utf-8")
    verify(markup.count("__PHYSICAL_ONLY__") == 1, "payload")
    view = markup.replace("__PHYSICAL_ONLY__", body)
    dest.mkdir(exist_ok=True)
    digest = evidence.write_once(dest / "stations.html", view.encode())
    saved = inv.pinned(dest / "stations.html", digest).decode()
    extracted = saved.split('id="records">', 1)[1].split("</script>", 1)[0]
    v = json.loads(extracted)
    verify(
        v == page
        and sum(bool(s["plots"][0]) for s in v["stations"]) == page["complete"]
        and sum(s["simultaneous_strict"] == "True" for s in v["stations"]) == page["strict"],
        "viewer readback",
    )
    meta = dict(
        count=len(data),
        rebuilt_years=support,
        bytes=len(view.encode()),
        sha256=digest,
        template=sha(markup.encode()),
        categories=dict(Counter(s["action"] for s in data.values())),
        final=h["final"],
        source=page["source"],
        study_only=True,
    )
    evidence.write_once(dest / "viewer.json", ledger.dump(meta))
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.source, a.dest)
