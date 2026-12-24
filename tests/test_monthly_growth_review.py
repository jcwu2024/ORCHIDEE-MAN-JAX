"""Integration checks for the D4 reference, strict and paired denominators."""

import csv
from collections import defaultdict

import numpy as np
import pytest

from research.monthly_coarse_graining import growth_review as r


def _synthetic(shift, reject):
    target = np.tile(np.arange(1., 51.)[:, None], (1, 6))
    modes, series = {}, {}
    for key in r.MODES:
        ok = key == "signed" or not reject
        main = dict(status="ok" if ok else "failed", call={"wall_s": 1.}, closure={"live": 0.})
        modes[key] = dict(calls=dict(full=main))
        series[key] = (target + shift if ok else None, None)
    return dict(params=[1.] * 4, arjv=1., physical="same", target=target, modes=modes,
                series=series, entrance_max_abs=None if reject else 0.)


def test_reference_failure_and_new_rejection_cannot_improve_score(tmp_path):
    sites = tuple("abcdef")
    refs = {"e": dict(status="failed", phase="forcing", reason="gate", last_integrated_clock=None)}
    missing = {"m96": "d", "m96-18": "c", "lstm": "b"}
    records = {
        k: {s: None if s in refs else _synthetic(0. if k.endswith("-18") else 1., missing.get(k) == s)
            for s in sites}
        for k in r.ge.LABELS
    }
    t = defaultdict(list)
    r.audit_targets(records, r.ge.LABELS, sites)
    r.summarize(records, r.ge.LABELS, "dev", sites, refs, {}, t)
    assert len(t["coverage"]) == 6 * 5 * 2
    assert sum(x["status"] == "reference_failed" for x in t["coverage"]) == 10
    assert not any(x["site"] == "e" for x in t["site_scores"])
    tab = {(v["mode"], v["panel"]): v for v in t["comparisons"]
           if v["before"] == "m96" and v["after"] == "m96-18" and v["period"] == "late" and v["metric"] == "mae"}
    m = tab["strict", "paired"]
    assert (m["total"], m["reference"], m["n"], m["lost"], m["regained"]) == (6, 5, 3, "c", "d")
    assert m["gain_AGB"] == 1. and not m["stable"]
    assert tab["strict", "common"]["n"] == 2
    assert tab["signed", "common"]["n"] == 5 and tab["signed", "common"]["stable"]
    assert all(v["n"] == (2 if v["mode"] == "strict" else 5) for v in t["annual"])
    assert all(v["mae_AGB"] == 0 for v in t["annual"] if v["model"] == "m96-18")
    dest = tmp_path / "check.tsv"
    r.table(dest, t["coverage"])
    with dest.open(encoding="utf8") as f:
        read = list(csv.DictReader(f, delimiter="\t"))
    assert all(x["phase"] == "forcing" and x["reason"] == "gate" for x in read if x["site"] == "e")
    records["m96"]["a"]["physical"] = "other"
    with pytest.raises(ValueError, match="different reference"):
        r.audit_targets(records, r.ge.LABELS, sites)
