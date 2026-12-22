"""Compare the four predeclared C1 endpoints on common sites, retaining coverage and failures."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from time import perf_counter, process_time

import numpy as np

from . import batch_choices as choices
from . import batch_fit
from . import bridge_scale_summary as review
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

MODELS = tuple(review.scale.MODELS)
PAIRS = (
    ("width20", "m48x20", "m96x20"),
    ("width_more", "m48x36", "m96x36"),
    ("data48", "m48x20", "m48x36"),
    ("data96", "m96x20", "m96x36"),
    ("both", "m48x20", "m96x36"),
)
SOURCES = (*review.SOURCES, "bridge_scale_compare", "batch_choices", "response_choices", "batch_fit", "window_fit")
SEED = 43
STATS = ("physical_mean", "mae", "abs_bias", "bias", "end_abs", "end_error", "rmse")


def keyed(rows, *keys):
    by = {tuple(r[k] for k in keys): r for r in rows}
    verify(len(by) == len(rows), f"duplicate C1 rows {keys}")
    return by


def same(values):
    first, *rest = values
    verify(all(x == first for x in rest), "unmatched experiment inputs")
    return first


def epochs(name, fit):
    years, arms = fit["contract"]["years"], fit["arms"]
    expected = {(site, arm) for site in years for arm in arms}
    rows = fit["history"]
    verify(len(expected) == 290 and len(rows) == fit["completed"] == 1450, "C1 full history")
    result, order = [], []
    for i in range(10):
        section = rows[145 * i : 145 * (i + 1)]
        examples = [e for r in section for e in r["examples"]]
        keys = [tuple(e["key"]) for e in examples]
        verify(
            len(keys) == 290
            and set(keys) == expected
            and all(
                r["epoch"] == i + 1 and r["step"] == 145 * i + j and len(r["examples"]) == 2
                for j, r in enumerate(section, 1)
            )
            and all(e["years"] == years[e["key"][0]] for e in examples),
            "C1 chronological batches and arm exposure",
        )
        order.extend(keys)
        parts = np.asarray([e["parts"] for e in examples])
        verify(parts.shape == (290, 15) and np.isfinite(parts).all(), "C1 loss components")
        result.append(
            dict(
                model=name,
                seed=SEED,
                epoch=i + 1,
                updates=len(section),
                arm_years=sum(e["years"] for e in examples),
                loss=fmean(r["loss"] for r in section),
                carbon=float(parts[:, :5].mean()),
                water_heat=float(parts[:, 5:].mean()),
                gradient=fmean(r["norm"] for r in section),
                update=fmean(r["update"] for r in section),
                cpu_s=sum(r["cpu_s"] for r in section),
                wall_s=sum(r["wall_s"] for r in section),
            )
        )
    verify(sum(r["arm_years"] for r in result) == fit["contract"]["total_years"], "C1 fit exposure")
    return result, order


def recorded_cost(fit, archive):
    """A resume inherits the update history, but its process counters start over."""
    current, pieces = fit, []
    while True:
        link = current.get("resume")
        start = 0 if link is None else link["step"]
        stop = current["completed"]
        rows = current["history"][start:]
        verify(
            0 <= start < stop == len(current["history"])
            and all(np.isfinite(current[k]) and 0 < sum(r[k] for r in rows) <= current[k] for k in ("cpu_s", "wall_s")),
            "C1 segment timing",
        )
        pieces.append(current)
        if link is None:
            break
        path = Path(link["folder"]).resolve()
        verify(
            path.is_relative_to(archive.resolve())
            and path.parts[-2:] == (fit["name"], str(SEED))
            and not (path / "complete.json").exists()
            and not (path / "failure.json").exists(),
            "C1 unfinished restart archive",
        )
        old = read_json(path / "run.json", link["report"])
        verify(
            old["completed"] == start
            and old["history"] == current["history"][:start]
            and all(
                old[k] == fit[k]
                for k in ("cpu", "name", "network", "contract", "initial", "starting", "source", "runtime", "physics")
            )
            and str(start) in old["checkpoints"]
            and old["checkpoints"] == {k: v for k, v in current["checkpoints"].items() if int(k) <= start},
            "C1 restart prefix or identity",
        )
        batch_fit.check_files(path, old)
        current = old
    return dict(
        segments=len(pieces),
        resume_steps=",".join(str(p["completed"]) for p in reversed(pieces[1:])),
        cpu_s=sum(p["cpu_s"] for p in pieces),
        wall_s=sum(p["wall_s"] for p in pieces),
        peak_mib=max(p["peak_mib"] for p in pieces),
        peak_private_mib=max((p["peak_private_mib"] for p in pieces if "peak_private_mib" in p), default=None),
    )


def training(fits, archive):
    curves, costs, orders = [], [], []
    for name, f in fits.items():
        rows, order = epochs(name, f)
        curves.extend(rows)
        orders.append(order)
        c = f["contract"]
        n = sum(y == 24 for y in c["years"].values())
        size, limit = review.scale.MODELS[name]
        verify(
            f["network"] == dict(seed=SEED, width=24, memory=int(size[1:]))
            and f["parameters"] == (34512 if size == "m48" else 75504)
            and (n == 20 if limit == 20 else 28 <= n <= 36)
            and c["normalization_years"] == 6
            and f["starting"]["step"] == 2900
            and f["batch"] == 2
            and f["rate"] == 0.00025,
            "C1 model specification",
        )
        costs.append(
            dict(
                model=name,
                seed=SEED,
                parameters=f["parameters"],
                long_sites=n,
                arm_years=c["total_years"],
                cpu=f["cpu"],
                **recorded_cost(f, archive),
                update_cpu_s=sum(r["cpu_s"] for r in rows),
                update_wall_s=sum(r["wall_s"] for r in rows),
                git=f["git"],
                pretraining=f["starting"]["weights"],
                final=f["checkpoints"]["1450"]["sha"],
            )
        )
    same(orders)
    for field in ("physics", "components", "arms"):
        same([f[field] for f in fits.values()])
    for label, a, b in PAIRS[:4]:
        left, right = fits[a], fits[b]
        old, new = (r["contract"]["years"] for r in (left, right))
        if label.startswith("width"):
            same([old, new])
        else:
            same([left["starting"], right["starting"]])
            same([left["initial"], right["initial"]])
            verify(old.keys() == new.keys() and all(new[k] >= old[k] for k in old), "C1 nested records")
    return dict(curves=curves, training=costs)


def checked_years(rows, periods):
    """Read the annual values back from the exported text, independently of the period reducer."""
    verify([int(r["year"]) for r in rows] == list(review.YEARS), "missing or repeated year")
    ref, pred = (
        np.asarray([[float(row[f"{key}_{v}"]) for v in review.OBS] for row in rows]) for key in ("ref", "model")
    )
    diff = pred[-24:] - ref[-24:]
    verify(np.isfinite(ref).all() and np.isfinite(pred).all(), "finite trajectory")
    for j, var in enumerate(review.OBS):
        r = periods[var]
        d = diff[:, j]
        expected = (
            ref[-24:, j].mean(),
            abs(d).mean(),
            abs(d.mean()),
            d.mean(),
            abs(d[-1]),
            d[-1],
            np.sqrt(np.mean(d**2)),
        )
        # Both TSVs have 12 significant digits. The underlying raw trajectory checks precede this readback.
        np.testing.assert_allclose([float(r[k]) for k in STATS], expected, atol=1.0e-7, rtol=1.0e-10)
        verify(r["n_years"] == "24" and r["unit"] == review.annual.UNITS[var], "score window and units")
    return ref


def long_index(data, windows):
    attempts, metrics, references = {}, {}, {}
    for name, tables in data.items():
        indexed = keyed(tables["attempts"], "backend", "site")
        verify(len(indexed) == sum(review.SIZES.values()) * 2, "original C1 denominator")
        expected = {k for k, r in indexed.items() if r["status"] == "ok"}
        by_year, by_var = defaultdict(list), defaultdict(dict)
        for row in tables.get("annual", ()):
            by_year[row["backend"], row["site"]].append(row)
        for row in tables.get("periods", ()):
            if row["window"] == "future24":
                slot = by_var[row["backend"], row["site"]]
                verify(row["variable"] not in slot, "repeated annual score")
                slot[row["variable"]] = row
        verify(set(by_year) == set(by_var) == expected, "scores for exactly the successful sites")
        for (backend, site), r in indexed.items():
            verify(int(r["train_years"]) == windows[name].get(site, 0), "training years")
            key = (backend, site)
            if key in expected:
                ref = checked_years(by_year[key], by_var[key])
                np.testing.assert_array_equal(references.setdefault(site, ref), ref)
        attempts[name], metrics[name] = indexed, by_var
    same([{k: (v["kind"], v["group"], v["physical"]) for k, v in t.items()} for t in attempts.values()])
    return attempts, metrics


def groups(indexed, backend):
    result = defaultdict(list)
    for (branch, site), r in indexed.items():
        if branch != backend:
            continue
        result[r["group"]].append(site)
        if r["group"] in ("old8", "b15_12"):
            result["first20"].append(site)
        if r["group"] in ("old8", "b15_12", "expanded"):
            result["all_long_candidates"].append(site)
    return result


def difference(left, right):
    diff = [b - a for a, b in zip(left, right, strict=True)]
    value = fmean(diff)
    base = fmean(left)
    omit = [(sum(diff) - v) / (len(diff) - 1) for v in diff] if len(diff) > 1 else []
    return dict(
        before=base,
        after=fmean(right),
        change=value,
        relative_change=value / base if base else None,
        wins=sum(v < 0 for v in diff),
        ties=diff.count(0),
        losses=sum(v > 0 for v in diff),
        median_change=median(diff),
        omit_min=min(omit, default=None),
        omit_max=max(omit, default=None),
    )


def long_scores(attempts, metrics):
    coverage, scores, pairs = [], [], []
    ref = attempts[MODELS[0]]
    for backend in review.BACKENDS:
        for group, sites in groups(ref, backend).items():
            valid = {m: {s for s in sites if (backend, s) in metrics[m]} for m in MODELS}
            common = sorted(set.intersection(*valid.values()))
            key = dict(
                backend=backend,
                group=group,
                planned=len(sites),
                physical=sum(ref[backend, s]["physical"] == "True" for s in sites),
                common=len(common),
            )
            for name, own in valid.items():
                coverage.append(
                    dict(
                        **key,
                        model=name,
                        ok=len(own),
                        omitted=" ".join(sorted(set(sites) - own)),
                        common_sites=" ".join(common),
                    )
                )
                for scope, selected in (("available", sorted(own)), ("common", common)):
                    if not selected:
                        continue
                    for var in review.OBS:
                        values = [metrics[name][backend, s][var] for s in selected]
                        average = {k: fmean(float(v[k]) for v in values) for k in STATS}
                        magnitude = fmean(abs(float(v["physical_mean"])) for v in values)
                        scores.append(
                            dict(
                                **key,
                                model=name,
                                scope=scope,
                                n=len(values),
                                variable=var,
                                unit=review.annual.UNITS[var],
                                **average,
                                normalized_mae=average["mae"] / magnitude if magnitude else None,
                                worst_mae=max(float(v["mae"]) for v in values),
                            )
                        )
            if not common:
                continue
            for edge, before, after in PAIRS:
                for var in review.OBS:
                    for field in ("mae", "abs_bias", "end_abs"):
                        left, right = (
                            [float(metrics[m][backend, s][var][field]) for s in common] for m in (before, after)
                        )
                        pairs.append(
                            dict(
                                **key,
                                edge=edge,
                                baseline=before,
                                candidate=after,
                                variable=var,
                                metric=field,
                                **difference(left, right),
                            )
                        )
    failures = [r for values in attempts.values() for r in values.values() if r["status"] != "ok"]
    return dict(coverage=coverage, scores=scores, pairs=pairs, failures=failures)


def development(data):
    summary, decisions, cases, signals = [], [], [], []
    planned = review.cross.SITES[:-1]
    for backend in review.BACKENDS:
        valid, sites, picked = {}, {}, {}
        for m, tables in data.items():
            sites[m] = {
                s: r for (s,), r in keyed([t for t in tables["dev_sites"] if t["backend"] == backend], "site").items()
            }
            verify(
                set(sites[m]) == set(review.cross.SITES)
                and sites[m][review.cross.OLD_FAILURE]["status"].startswith("physical_"),
                "C1 validation slots",
            )
            valid[m] = {s for s in planned if sites[m][s]["status"] == "ok"}
            rows = [dict(r) for r in tables.get("dev_choices", ()) if r["backend"] == backend]
            picked[m] = keyed(rows, "site", "target")
            verify(set(picked[m]) == {(s, arm) for s in valid[m] for arm in review.dev.ARMS}, "decision coverage")
            for r in rows:
                cases.append(r)
                for method in ("own", "shared"):
                    for period in ("fit", "future"):
                        k = f"{method}_{period}_delta"
                        r[k] = float(r[k]) if r[k] not in (None, "") else None
                        verify(r[k] is None if r[method] == "tie" else np.isfinite(r[k]), "choice evidence")
        common = set.intersection(*valid.values())
        for m in MODELS:
            for scope, selected in (("available", valid[m]), ("common", common)):
                subset = [sites[m][s] for s in sorted(selected)]
                key = dict(backend=backend, model=m, scope=scope, planned_sites=len(planned), n=len(subset))
                summary.append(
                    dict(
                        **key,
                        arms_ok=sum(int(sites[m][s]["successful_arms"]) for s in planned),
                        informative=sum(int(sites[m][s]["reference_informative_signs"]) for s in planned),
                        eligible=sum(int(r["eligible_signs"]) for r in subset),
                        right=sum(int(r["right_signs"]) for r in subset),
                        **{
                            k: fmean(float(r[k]) for r in subset) if subset else None
                            for k in ("A", "B", "D", "AGB_response", "BGB_response")
                        },
                    )
                )
                for method in ("own", "shared"):
                    for label, targets in (("original", ("base",)), ("changed", review.dev.CHANGED)):
                        counts = choices.group_counts(picked[m], picked[m], sorted(selected), targets, method)
                        decisions.append(
                            dict(
                                **key,
                                method=method,
                                target=label,
                                planned=len(planned) * len(targets),
                                scored=counts["common"],
                                **{
                                    k.removeprefix("after_"): v
                                    for k, v in counts.items()
                                    if k.startswith("after_") and k != "after_n"
                                },
                            )
                        )
                for var in review.OBS:
                    items = [
                        r
                        for r in data[m].get("dev_signals", ())
                        if r["backend"] == backend
                        and r["variable"] == var
                        and r["site"] in selected
                        and r["informative"] == "True"
                    ]
                    signals.append(
                        dict(
                            **key,
                            variable=var,
                            eligible=len(items),
                            right=sum(r["same_direction"] == "True" for r in items),
                            response=fmean(float(r["response_relative"]) for r in items) if items else None,
                        )
                    )
    return dict(development=summary, decisions=decisions, cases=cases, signals=signals)


def collect(root, ident):
    sources = scripts(review.SOURCES)
    data, proof, fits = {}, {}, {}
    for name in MODELS:
        tables = defaultdict(list)
        records, receipts = [], {}
        for kind in review.KINDS:
            rows, record, digest = review.load(root, name, SEED, kind, sources)
            verify(record["runtime"] == ident and not record["technical"], "C1 review issue")
            for label, values in rows.items():
                verify(all(r["model"] == name and r["seed"] == str(SEED) for r in values), "C1 model identity")
                tables[label].extend(values)
            records.append(record["proof"])
            receipts[kind] = digest
        fit = same([r["fit"] for r in records])
        folder = Path(same([r["fit_path"] for r in records]))
        verify(folder.resolve().is_relative_to(root.resolve()) and fit["step"] == 1450, "C1 original fit")
        meta = read_json(folder / "run.json", fit["report"])
        weights = meta["checkpoints"]["1450"]
        verify(
            meta["contract"]["years"] == same([r["training_windows"] for r in records])
            and fit["weights"] == weights["sha"] == sha(folder / weights["file"]),
            "C1 endpoint identities",
        )
        data[name], fits[name] = tables, meta
        proof[name] = dict(reviews=receipts, fit=fit, path=str(folder))
    windows = {k: r["contract"]["years"] for k, r in fits.items()}
    attempts, metrics = long_index(data, windows)
    costs = training(fits, root / review.scale.BASE / "restart")
    return costs | long_scores(attempts, metrics) | development(data), proof


def run(args):
    started = process_time(), perf_counter()
    verify(
        args.root.resolve() == review.scale.ROOT.resolve()
        and not args.output.exists()
        and args.output.resolve() == (args.root / review.scale.BASE / "comparison" / str(SEED)).resolve(),
        "fresh C1 comparison",
    )
    proc, ident = runtime(args)
    ids, source = identity(args), scripts(SOURCES)
    tables, proof = collect(args.root, ident)
    verify(scripts(SOURCES) == source and proc.cpu_affinity() == [args.cpu], "C1 changed source or affinity")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: review.report.save(args.output / (k + ".tsv"), v) for k, v in tables.items() if v}
    record = dict(
        **ids,
        protocol=review.scale.protocol_digest(),
        dev_protocol=review.cross.protocol_digest(),
        source=source,
        runtime=ident,
        seed=SEED,
        proof=proof,
        files=files,
        cpu_s=process_time() - started[0],
        wall_s=perf_counter() - started[1],
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), tables=len(files)))
    print("C1", {k: len(v) for k, v in tables.items()}, round(record["cpu_s"], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
