"""Summarize annual PFT14 histories without treating years as independent sites."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .audit_v6 import require, write_csv
from .screen_roots import YEARS


def masks(alloc, root, gpp):
    neg = alloc < 0
    near = root <= 1e-7
    return dict(
        negative=neg,
        near=near,
        negative_near=near & neg,
        negative_near_gpp=near & neg & (gpp > 0),
        near_zero_gpp=near & (gpp == 0),
    )


def load(folder, name):
    with (folder / name).open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def summarize(folder):
    par = load(folder, "parameters.csv")
    rows = load(folder, "fortran_train.csv")
    ids = [r["site"] for r in par]
    require(
        len(set(ids)) == len(ids) == 535
        and [(r["site"], int(r["year"])) for r in rows] == [(site, y) for site in ids for y in YEARS],
        "scope",
    )

    def field(k):
        return np.array([float(r[k]) for r in rows]).reshape(len(ids), len(YEARS))

    a = field("BM_ALLOC_ROOT")
    root = field("ROOT_M")
    gpp = field("GPP")
    age = field("AGE")
    bgb = 0.02 * (field("SAP_M_BE") + field("HEART_M_BE") + root)
    events = masks(a, root, gpp)
    require((field("VEGET_MAX") == 1).all() and (root >= 0).all(), "stand")
    constants = dict(
        S0=0.35, MIN_LTOLSR=0.2, MAX_LTOLSR=0.5, ECUREUIL=0.0, F_FRUIT=0.025, EXT_COEFF=0.5, LEAFAGECRIT=730.0
    )
    require(all(float(p[k]) == v for k, v in constants.items() for p in par), "allocation deck")
    sites = []
    for i, site in enumerate(ids):
        rec = dict(site=site, lon=rows[i * len(YEARS)]["lon"], lat=rows[i * len(YEARS)]["lat"])
        for k, e in events.items():
            hits = np.flatnonzero(e[i])
            rec[k + "_years"] = len(hits)
            rec[k + "_first"] = YEARS[hits[0]] if len(hits) else None
            rec[k + "_first_step"] = hits[0] + 1 if len(hits) else None
            rec[k + "_first_age"] = age[i, hits[0]] if len(hits) else None
        sites.append(rec)
    years = []
    for t, y in enumerate(YEARS):
        rec = dict(year=y, step=t + 1)
        for k, e in events.items():
            rec[k] = int(e[:, t].sum())
            rec[k + "_ever"] = int(e[:, : t + 1].any(1).sum())
        years.append(rec)
    summary = []
    for k, e in events.items():
        ever = e.any(1)
        first = e.argmax(1)[ever]
        summary.append(
            dict(
                event=k,
                sites=ever.sum(),
                site_years=e.sum(),
                median_first_step=np.median(first + 1),
                median_internal_age=np.median(age[ever, first]),
                median_gpp=np.median(gpp[e]),
                median_bgb=np.median(bgb[e]),
            )
        )
    alt = []
    for k, values in [("negative", [0.0, -1e-4, -0.01, -0.1]), ("near", [1e-8, 1e-7, 1e-6])]:
        for threshold in values:
            e = a < threshold if k == "negative" else root <= threshold
            alt.append(
                dict(
                    event=k,
                    threshold=threshold,
                    sites=e.any(1).sum(),
                    site_years=e.sum(),
                    negative_and_near_sites=(e & events["near" if k == "negative" else "negative"]).any(1).sum(),
                )
            )
    params = []
    exposed = events["negative"].any(1)
    for k in ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME"):
        x = np.array([float(p[k]) for p in par])
        cuts = np.percentile(x, [25, 50, 75])
        group = np.searchsorted(cuts, x, side="left")
        for i in range(4):
            select = group == i
            params.append(
                dict(
                    field=k,
                    quartile=i + 1,
                    lo=x[select].min(),
                    hi=x[select].max(),
                    sites=select.sum(),
                    negative_sites=exposed[select].sum(),
                    fraction=exposed[select].mean(),
                    median_ever=np.median(x[exposed]),
                    median_never=np.median(x[~exposed]),
                )
            )
    dest = folder / "summary"
    dest.mkdir(exist_ok=False)
    for name, table in [
        ("sites", sites),
        ("years", years),
        ("events", summary),
        ("thresholds", alt),
        ("parameter_groups", params),
    ]:
        write_csv(dest / (name + ".csv"), table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
