"""Read-only year-by-year view of D3 long sites accepted by every P3 model."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from . import large_eval as ev
from . import large_eval_report as audit
from . import large_eval_score as score
from . import large_results as res
from . import large_run as run
from . import teacher_bulk as bulk
from .delivery_capture import sha, verify

KEYS = res.MODELS[1:]


def summarize(models, sites, mode):
    """Each year uses the same matched roster. Calculate absolute deviations before averaging."""
    verify(tuple(models) == KEYS and mode in score.MODES, "expected the four P3 endpoints")
    verify(sites and len(set(sites)) == len(sites), "empty or repeated long site")
    base = models[KEYS[0]]
    for members in models.values():
        verify(tuple(members) == tuple(sites), "incomplete long roster")
        for s, row in members.items():
            verify(row["physical"] == base[s]["physical"], "unmatched reference")
            stock, process = row["series"][mode]
            verify((stock is None) == (process is None), "partial series")
    common = [s for s in sites if all(m[s]["series"][mode][0] is not None for m in models.values())]
    verify(common, "no common sites")
    ref = np.stack([base[s]["target"] for s in common])
    verify(ref.shape == (len(common), 50, 6), "annual physical shape")
    rows = []
    for key, members in models.items():
        pred, process = (np.stack(a) for a in zip(*(members[s]["series"][mode] for s in common), strict=True))
        verify(pred.shape == ref.shape and process.shape == (len(common), 50, 4), "annual forecast shape")
        verify(all(np.isfinite(a).all() for a in (pred, ref, process)) and np.all(process >= 0), "invalid annual data")
        error = pred - ref
        cols = {}
        for name, matrix, keys in (
            ("ref", ref, score.CARBON),
            ("mae", abs(error), score.CARBON),
            ("bias", error, score.CARBON),
            ("mae", process, score.PROCESS),
        ):
            for field, values in zip(keys, matrix.mean(axis=0).T, strict=True):
                cols[name + "_" + field] = values
        for i in range(50):
            rows.append(
                dict(
                    model=key,
                    mode=mode,
                    year=i + 1961,
                    n=len(common),
                    eligible=len(sites),
                    **{k: float(v[i]) for k, v in cols.items()},
                )
            )
    return common, rows


def check_windows(rows, means):
    """Reconcile independent calendar-first summaries to the released station-first scores."""
    measures = tuple(k for k in res.MEASURES if not k.startswith("persistent_"))
    for mode in score.MODES:
        for key in KEYS:
            data = [r for r in rows if (r["model"], r["mode"]) == (key, mode)]
            verify([r["year"] for r in data] == list(range(1961, 2011)), "missing or repeated calendar year")
            for label, (start, end) in score.WINDOWS.items():
                match = [
                    r
                    for r in means
                    if (r["model"], r["mode"], r["group"], r["period"]) == (key, mode, "long_four", label)
                ]
                verify(len(match) == 1 and all(r["n"] == int(match[0]["ok"]) for r in data), "different long samples")
                block = data[start - 1961 : end - 1960]
                np.testing.assert_allclose(
                    [np.mean([r[k] for r in block]) for k in measures],
                    [float(match[0][k]) for k in measures],
                    rtol=1e-9,
                    atol=1e-12,
                )


def render(root):
    source = (bulk.HERE / "LARGE_MANIFEST.json").read_bytes()
    release = json.loads(source)
    verify(not release["absent"] and release["method"] == ev.contract(), "unfinished or changed D3")
    means = (bulk.HERE / "LARGE_MEANS.tsv").read_bytes()
    verify(sha(means) == release["tables"]["LARGE_MEANS.tsv"], "changed summary")
    ds = run.data.Dataset(root, "P3", release["release"])
    long = res.admitted_groups(ds.roster)["long"]
    models = {}
    for key in KEYS:
        proof = release["models"][key]
        folder, r, _ = run.read(root, "P3", key.split("-")[1], "eval", ev.SOURCES, pin=proof["evaluation"]["report"])
        verify(
            r["fit"] == proof["training"]["joint"]["final"]
            and r["release"] == release["release"]
            and r["roster"] == ds.roster
            and tuple(r["sites"]) == ds.sites,
            "evaluation identity",
        )
        models[key] = {s: audit.read_site(folder / s, s, ds.roster[s], r["sites"][s]) for s in long}
    groups, rows = {}, []
    for mode in score.MODES:
        groups[mode], part = summarize(models, long, mode)
        rows.extend(part)
    check_windows(rows, list(csv.DictReader(io.StringIO(means.decode("utf8")), delimiter="\t")))
    values = res._table(rows)
    note = dict(
        source=sha(source),
        script=sha(Path(__file__).read_bytes()),
        eligible=long,
        common=groups,
        annual=sha(values.encode("utf8")),
    )
    return {"LARGE_ANNUAL.tsv": values, "LARGE_ANNUAL_MANIFEST.json": json.dumps(note, indent=2) + "\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    tables = render(args.root)
    res.files.output(bulk.HERE, tables, create=args.create)
    print("Reconciled all annual records and four windows", sha(tables["LARGE_ANNUAL.tsv"].encode("utf8")))
