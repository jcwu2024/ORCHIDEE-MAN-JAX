"""D18-E01 lightweight replay of frozen forecasts. No JAX, teacher solver or model execution."""

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ..d17 import route
from ..d17.split import require, sha
from . import eval_audit as audit
from . import eval_biomass as bio
from . import eval_pins as pin
from . import eval_process as process
from . import metrics as M


def write(file, rows):
    """One pass, no overwrite. Leave undefined ratios blank, preserve round-trip precision."""
    it = iter(rows)
    first = next(it)
    with ExitStack() as stack:
        stream = stack.enter_context(file.open("xb"))
        if file.suffix == ".gz":
            stream = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0))
        sink = stack.enter_context(io.TextIOWrapper(stream, encoding="utf-8", newline=""))
        w = csv.DictWriter(sink, fieldnames=list(first), delimiter="\t", lineterminator="\n")
        w.writeheader()

        def emit(row):
            w.writerow(
                {k: None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v for k, v in row.items()}
            )

        emit(first)
        for row in it:
            emit(row)


def annual_rows(identity, sites, data, carbon):
    fields = [(j, k) for j, k in enumerate(M.SCALAR) if (k in M.STOCK) == carbon]
    for i, s in enumerate(sites):
        for t in range(5 * int(data["length"][i])):
            x = data["annual"][i, :, t]
            yield dict(
                **identity,
                site=s,
                year=1961 + t,
                **{p + "_" + k: x[r, j] for j, k in fields for r, p in enumerate(("model", "teacher"))},
            )


def annotate(identity, sites, data, history, tables):
    good = data["length"] == 10
    strict = good & (data["negative"].sum(1) == 0)
    keys = [s for i, s in enumerate(sites) if good[i]]
    require(keys, "no complete trajectory")
    x = data["annual"][good, :, :, 2:4]
    rows = bio.sites_table(identity, keys, x, history)
    scale = bio.counts(rows)
    if history is not None:
        require(len(keys) == history["passed"] and strict.sum() == history["strict"], "validation success changed")
        np.testing.assert_allclose(scale["score"], history["score"], rtol=0, atol=pin.TOL)
        for i, site in enumerate(keys):
            old = history["rows"][site]
            np.testing.assert_array_equal(x[i, 1], old["reference"])
            gap = np.abs(x[i, 0] - old["predicted"])
            for j, pool in enumerate(M.STOCK):
                tables["alignment"].append(
                    dict(
                        **identity,
                        site=site,
                        pool=pool,
                        years=50,
                        identical_reference=1,
                        max_abs_gap=gap[:, j].max(),
                        max_gap_year=1961 + gap[:, j].argmax(),
                        exceed=int((gap[:, j] > pin.TOL).sum()),
                    )
                )
    for row, ok in zip(rows, strict[good], strict=True):
        row["strict"] = int(ok)
    tables["by_site"].extend(rows)
    tables["overview"].append(dict(**identity, planned=len(sites), strict=int(strict.sum()), **scale))
    on_signed = data["daily"][good]
    panel, stations = process.profile_rows(on_signed, keys, identity, True)
    tables["process"].extend(panel)
    tables["process_by_site"].extend(stations)
    labels = np.array([bool(row["late_group"]) for row in rows])
    tables["process_slices"].extend(process.subset_rows(on_signed, identity, labels))
    main, year = bio.summary(identity, keys, x, rows)
    tables["biomass"].extend(main)
    tables["by_year"].extend(year)
    return rows


def common_strict(group, sites, data, panels, tables):
    """Supplement only where strict coverage differs. Never remove a station from the primary tables."""
    common = set(sites)
    for e in pin.EPOCHS:
        common.intersection_update(r["site"] for r in panels[group, e] if r["strict"])
    if not common or len(common) == len(sites):
        return
    ix = [i for i, s in enumerate(sites) if s in common]
    keys = [sites[i] for i in ix]
    matched = []
    for e in pin.EPOCHS:
        ident = dict(group=group, epoch=e)
        subset = [r for r in panels[group, e] if r["site"] in common]
        require(keys == [r["site"] for r in subset], "strict subset order")
        matched.append(subset)
        x = data[e]["annual"][ix, :, :, 2:4]
        tables["strict_common"].extend(bio.summary(ident, keys, x, subset)[0])
        tables["strict_process"].extend(process.profile_rows(data[e]["daily"][ix], keys, ident)[0])
    tables["strict_paired"].extend(bio.compare(group, matched)[0])


def tables_for_group(group, sites, data, history, tables, panels):
    for e in pin.EPOCHS:
        ident = dict(group=group, epoch=e)
        original = history[e] if group == "validation" else None
        rows = annotate(ident, sites, data[e], original, tables)
        panels[group, e] = rows
    changes, detail = bio.compare(group, [panels[group, e] for e in pin.EPOCHS])
    tables["paired"].extend(changes)
    tables["changes_by_site"].extend(detail)
    tables["process_change"].extend(process.compare(group, tables["process_by_site"]))
    common_strict(group, sites, data, panels, tables)


def analyze(root, fit, destination):
    groups, index, history = audit.sources(fit)
    proof = audit.smoke(root, groups, index, history)
    home, run, cert = audit.completed(root, groups)
    destination.mkdir(parents=True, exist_ok=False)
    tables = defaultdict(list)
    panels = {}
    annual = {}
    for group in pin.GROUPS:
        data, coverage, batches = audit.group_arrays(home, group, groups, index, history, cert["done"])
        tables["coverage"].extend(coverage)
        tables["batches"].extend(batches)
        tables_for_group(group, groups[group], data, history, tables, panels)
        for e in pin.EPOCHS:
            annual[group, e] = {k: data[e][k] for k in ("length", "annual")}
        del data
    tables["profiles"], tables["sensitivity"] = bio.profiles(panels)
    # A convenience view only. All station rows remain in by_site, including these cases.
    marked = {(r["group"], r["site"]) for r in tables["by_site"] if r["severe"] or r["stalled"]}
    if marked:
        tables["flags"] = sorted(
            (r for r in tables["by_site"] if (r["group"], r["site"]) in marked),
            key=lambda r: (r["group"], r["site"], r["epoch"]),
        )
    require(
        len(tables["alignment"]) == 268 and not any(r["exceed"] for r in tables["alignment"]), "validation tolerance"
    )
    require(len(tables["coverage"]) == 1204 and len(tables["batches"]) == 78, "all assigned jobs")
    for r in tables["overview"]:
        if r["sites"] == r["planned"]:
            require(r["late_group"] == {"train": 69, "validation": 17}[r["group"]], "reference stratum")
    for name, rows in tables.items():
        suffix = ".tsv.gz" if name == "process_by_site" else ".tsv"
        write(destination / (name + suffix), rows)
    for carbon, file in ((True, "annual.tsv"), (False, "annual_process.tsv.gz")):
        write(
            destination / file,
            (row for (g, e), a in annual.items() for row in annual_rows(dict(group=g, epoch=e), groups[g], a, carbon)),
        )
    timing = tables["batches"]
    info = dict(
        runtime=run,
        source=route.BIND,
        fit=pin.CODE,
        pins=pin.PINS,
        normalization=audit.NORM,
        binding=audit.BINDING,
        steps=[340, 510],
        batch=pin.WIDTH,
        updates=0,
        test_targets=0,
        max_gap={
            str(e): max(r["gap"] for r in timing if r["group"] == "validation" and r["epoch"] == e) for e in pin.EPOCHS
        },
        cpu=proof["alignment"],
        device_build=cert["build"],
        differences=[k for k, v in cert["done"].items() if v["different"]],
        stage_seconds={
            k: sum(r[k] for r in timing)
            for k in ("seconds", "read", "wait", "stack", "transfer", "compute", "readback", "score")
        },
        max_closure=float(max(r["residual_max"] for r in tables["coverage"] if r["years"])),
        signed_or_failed=[r for r in tables["coverage"] if not r["strict"]],
        table_rows={k: len(v) for k, v in tables.items()},
        table_hashes={p.name: sha(p.read_bytes()) for p in sorted(destination.iterdir())},
    )
    route.write(
        destination / "verified.json", (json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    )
    print("verified", run, info["max_gap"], "failed or signed", len(info["signed_or_failed"]))
    for row in tables["overview"]:
        print(row)
    require(not info["differences"], "validation changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    analyze(args.root.resolve(), args.fit.resolve(), args.destination.resolve())
