"""Cross-check the released D8 tables from daily outputs, including restored copies."""

import csv
import json
from collections import Counter

import numpy as np

from . import joint_common as jc
from . import net5_canopy
from . import net5_common as study
from . import net5_scores as scores
from .delivery_capture import sha, verify

METRICS = ("mae", "net5_mae", "late_net_abs")
STOCKS = ("AGB", "BGB")
MODES = ("strict", "signed")


def stock(path, field):
    """Re-read daily arrays only. Bypass saved annual arrays and both scoring routines."""
    with np.load(path, allow_pickle=False) as data:
        x = data[field]
    verify(x.shape == (18250, 10 if field == "native" else 6) and np.isfinite(x).all(), "daily array")
    return x[364::365, 2:4]


def errors(truth, pred):
    """Integrate signed annual increments, including the first five-year window from zero."""
    verify(truth.shape == pred.shape == (50, 2), "50 annual stocks")
    increments = [np.diff(x, axis=0, prepend=np.zeros((1, 2))) for x in (truth, pred)]
    diff = increments[1] - increments[0]
    five = np.array([np.convolve(x, np.ones(5), mode="valid") for x in diff.T])
    verify(five.shape == (2, 46), "window count")
    return np.array([abs(pred - truth).mean(0), abs(five).mean(1), abs(diff[-15:].sum(0))])


def by_site(root, path, records):
    prior = root / jc.OUT
    new = root / study.OUT / path
    panel = {
        s: tag
        for tag in ("new", "prior")
        for s in json.loads((prior / "eval" / f"{tag}-C-01" / "run.json").read_bytes())["sites"]
    }
    reference = {s: stock(prior / "use" / f"{s}-01" / "reference.npz", "native") for s in jc.SITES}
    computed, diffs = {}, []
    seen = set()
    for r in records:
        s, arm, mode = key = (r["site"], r["model"], r["mode"])
        verify(s in reference and arm in ("C", "G") and mode in MODES and key not in seen, "unexpected forecast")
        seen.add(key)
        folder = prior / "eval" / f"{panel[s]}-C-01" if arm == "C" else new
        file = folder / s / (mode + ".npz")
        verify(file.is_file() == (r["status"] == "ok"), "status")
        if not file.is_file():
            verify(r["mae_AGB"] == "NA" and r["mae_BGB"] == "NA", "failure scored")
            continue
        value = computed[key] = errors(reference[s], stock(file, "obs"))
        old = np.array([[float(r[name + "_" + k]) for k in STOCKS] for name in METRICS])
        diffs.append(float(np.max(abs(value - old))))
    verify(len(seen) == 76 and max(diffs) < 1e-10, "daily score mismatch")
    return computed, max(diffs)


def audit(root, report_pin, attempt=1):
    """Rebuild all four publications, then check site, pair and group errors against daily stocks."""
    folder = root / study.OUT / f"report-{attempt:02}"
    r, token = study.receipt(folder, "report", scores.SOURCES, report_pin)
    tables, binding = scores.collect(root, r["attempt"], r["forecast"])
    verify(all(r[k] == v for k, v in binding.items()), "report binding")
    parsed = {}
    for tag, data in tables.items():
        meta = r["tables"][tag]
        verify(
            (folder / f"NET5_{tag}.tsv").read_bytes() == data
            and meta == dict(rows=len(data.splitlines()) - 1, bytes=len(data), sha256=sha(data)),
            "publication " + tag,
        )
        if tag != "ANNUAL":
            parsed[tag] = list(csv.DictReader(data.decode("utf8").splitlines(), delimiter="\t"))
    calculated, site_max = by_site(root, f"forecast-{r['attempt']:02}", parsed["SITES"])
    errors_max = []
    for row in parsed["PAIRS"]:
        s, mode = row["site"], row["mode"]
        c, g = (calculated.get((s, k, mode)) for k in ("C", "G"))
        if c is None or g is None:
            verify(all(v == "NA" for k, v in row.items() if k.endswith("_delta")), "failed pair")
            continue
        delta = np.array([[float(row[f"{metric}_{k}_delta"]) for k in STOCKS] for metric in METRICS])
        errors_max.append(float(np.max(abs(delta - (g - c)))))
    rosters = scores.cohorts()
    for row in parsed["GROUPS"]:
        mode = row["mode"]
        sites = rosters[row["group"]]
        common = {s for s in sites if all((s, m, mode) in calculated for m in ("C", "G"))}
        verify(int(row["n"]) == len(sites) and int(row["common"]) == len(common), "denominator")
        if not common:
            verify(row["delta"] == "NA", "unexpected mean")
            continue
        verify(set(row["sites"].split("|")) == common, "paired stations")
        i, j = METRICS.index(row["metric"]), STOCKS.index(row["stock"])
        c, g = (np.array([calculated[s, m, mode][i, j] for s in sorted(common)]) for m in ("C", "G"))
        v = [float(row[k]) for k in ("C", "G", "delta", "median_delta")]
        errors_max.append(float(np.max(abs(np.array(v) - [c.mean(), g.mean(), (g - c).mean(), np.median(g - c)]))))
        verify(int(row["better"]) == sum(g < c) and int(row["worse"]) == sum(g > c), "paired counts")
    verify(max(errors_max) < 1e-10, "paired errors")
    return dict(
        report=token,
        canopy=net5_canopy.audit(root, r["forecast"]),
        tables={k: sha(v) for k, v in tables.items()},
        forecast=r["forecast"],
        checkpoint=r["model"]["checkpoint"],
        network=r["model"]["network"],
        adam=r["model"]["adam"],
        scored=dict(Counter(f"{m}_{mode}" for _, m, mode in calculated)),
        sites=len(jc.SITES),
        score_max=site_max,
        contrast_max=max(errors_max),
    )
