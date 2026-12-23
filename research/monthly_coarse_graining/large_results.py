"""D3 small paired tables, with explicit denominators and failures, from audited fixed-endpoint forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import large_cost_release as files
from . import large_eval_report as evaluation
from . import large_eval_score as score
from . import large_reference as ref
from . import large_run as run
from . import large_schedule as plan
from . import large_training_report as training
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_report as release
from .delivery_capture import sha, verify
from .teacher50_report import table

MODELS = tuple(f"{k}-{m}" for k, models in plan.MODELS.items() for m in models)
MAIN = "P3-m48"
MEASURES = (
    "mae_AGB",
    "mae_BGB",
    "persistent_AGB",
    "persistent_BGB",
    "bias_AGB",
    "bias_BGB",
    *(f"mae_{k}" for k in (*score.CARBON[2:], *score.PROCESS)),
)
IMP = {k for k in MEASURES if not k.startswith("bias_")}
PAIRED = (
    "before",
    "after",
    "delta",
    "median_delta",
    "improved",
    "equal",
    "worsened",
    "loo_min",
    "loo_max",
    "worst_omission",
)


def _small(row):
    def cell(x):
        if x is None:
            return "NA"
        if isinstance(x, float):
            verify(np.isfinite(x), "nonfinite exported measure")
            return format(x, ".11g")
        if isinstance(x, bool):
            return int(x)
        return x

    return {k: cell(v) for k, v in row.items()}


def _table(rows):
    verify(rows and all(tuple(row) == tuple(rows[0]) for row in rows), "inconsistent comparison schema")
    return table([_small(r) for r in rows])


def _scores(sites, mode):
    return {k: v["modes"][mode]["outcome"] for k, v in sites.items()}


def average(models, groups):
    for mode in score.MODES:
        scores = {k: _scores(rows, mode) for k, rows in models.items()}
        for group, ids in groups.items():
            if not ids:
                continue
            sets = {group: ids}
            if group in ("long", "short") and all(k in scores for k in MODELS[1:]):
                common = tuple(s for s in ids if all(scores[k][s] is not None for k in MODELS[1:]))
                sets[group + "_four"] = common
            for label, roster in sets.items():
                for model, s in scores.items():
                    if model == MODELS[0] and label != group:
                        continue
                    for window in score.WINDOWS:
                        r = score.average(s, roster, window)
                        yield dict(
                            model=model,
                            mode=mode,
                            group=label,
                            period=window,
                            ok=r["n"],
                            total=r["total"],
                            **{k: r["values"].get(k) for k in MEASURES},
                        )


def pairs(models, groups):
    if MAIN not in models:
        return
    for mode in score.MODES:
        scores = {k: _scores(rows, mode) for k, rows in models.items()}
        for other in scores:
            if other == MAIN:
                continue
            coverage = other == MODELS[0]
            a, b = (other, MAIN) if coverage else (MAIN, other)
            names = ("initial", "added", "second", "third", "short") if coverage else ("long", "short")
            for label in names:
                ids = groups[label]
                if not ids:
                    continue
                for period in ("late", "end"):
                    r = score.matched(scores[a], scores[b], ids, period)
                    for name in MEASURES:
                        if name not in IMP or (period == "end" and name not in ("mae_AGB", "mae_BGB")):
                            continue
                        v = r["metrics"].get(name, {})
                        yield dict(
                            before_model=a,
                            after_model=b,
                            mode=mode,
                            group=label,
                            period=period,
                            metric=name,
                            total=r["total"],
                            paired=r["n"],
                            lost=",".join(r["lost"]) or "-",
                            gained=",".join(r["gained"]) or "-",
                            both_failed=",".join(r["both_failed"]) or "-",
                            stable_stocks=r["both_lower_no_new_failure"]
                            if mode == "strict" and period == "late"
                            else None,
                            **{k: v.get(k) for k in PAIRED},
                        )


def station_records(models, roster, groups):
    second = set(release.candidates("P2"))
    for model, sites in models.items():
        for site, row in sites.items():
            cohort = "P1" if site in groups["initial"] else ("P2" if site in second else "P3")
            trained = roster[site]["last"] if model != MODELS[0] or cohort == "P1" else None
            for mode, r in row["modes"].items():
                call = r["calls"]["full"]
                o = r["outcome"] or {}
                clock = call["first_failure_clock"]
                yield dict(
                    model=model,
                    site=site,
                    cohort=cohort,
                    train_end=trained,
                    mode=mode,
                    status=call["status"],
                    failure_clock=clock,
                    failure_year=(1961 + (clock - 1) // 17520) if clock else None,
                    reason=" ".join(call.get("reason", "OK").split()),
                    negative_days=call["negative_days"],
                    live_peak=(call.get("closure") or {}).get("live_gC"),
                    mode_gap=row["entrance_max_abs"],
                    physical_AGB2010=float(row["target"][-1, 0]),
                    physical_BGB2010=float(row["target"][-1, 1]),
                    **{f"late_{m}": o.get("late", {}).get(m) for m in MEASURES},
                    **{
                        f"{span}_{m}_{s}": o.get(span, {}).get(m + "_" + s)
                        for span, m in (("late", "ref"), ("end", "bias"), ("full", "mae"), ("early", "mae"))
                        for s in score.STOCK
                    },
                )


def responses(models):
    summary = []
    choices = []
    signals = []
    for model, sites in models.items():
        for mode in score.MODES:
            items = {s: sites[s]["modes"][mode] if s in sites else None for s in ref.SITES}
            outcomes = [item["response"] if item else None for item in items.values()]
            for method in ("own", "shared"):
                r = score.choice_counts(outcomes, method)
                base = r["nominal"]
                alt = r["changed"]
                summary.append(
                    dict(
                        model=model,
                        mode=mode,
                        residual=method,
                        **{k: r[k] for k in ("complete", "attempted", "A", "D", "same_sign", "informative")},
                        nominal=base["n"],
                        false_moves=base["wrong"],
                        base_ties=base["ties"],
                        base_worse=base["future"]["worsen"],
                        changed=alt["n"],
                        correct=alt["correct"],
                        changed_ties=alt["ties"],
                        **{window + "_" + k: v for window in ("fit", "future") for k, v in alt[window].items()},
                    )
                )
            for (site, item), r in zip(items.items(), outcomes, strict=True):
                if r is None:
                    reason = (
                        "no accepted teacher"
                        if item is None
                        else " ".join(
                            f"{k} {item['calls'][k].get('reason', '')}"
                            for k in ref.ARMS
                            if item["calls"][k]["status"] != "ok"
                        )
                    )
                    choices.append(
                        dict(
                            model=model,
                            mode=mode,
                            site=site,
                            status=" ".join(reason.split()),
                            target=None,
                            physical=None,
                            shared=None,
                            own=None,
                            shared_fit_delta=None,
                            shared_future_delta=None,
                            own_fit_delta=None,
                            own_future_delta=None,
                            own_physics_effect=None,
                            own_response_term=None,
                            own_baseline_term=None,
                        )
                    )
                    continue
                for choice in r["choices"]:
                    selected = [t for t in r["terms"] if t["target"] == choice["target"] and t["step"] == choice["own"]]
                    terms = selected[0] if selected else {}
                    choices.append(
                        dict(
                            model=model,
                            mode=mode,
                            site=site,
                            status="ok",
                            **{
                                k: choice[k]
                                for k in (
                                    "target",
                                    "physical",
                                    "shared",
                                    "own",
                                    "shared_fit_delta",
                                    "shared_future_delta",
                                    "own_fit_delta",
                                    "own_future_delta",
                                )
                            },
                            own_physics_effect=terms.get("physical_change"),
                            own_response_term=terms.get("response_term"),
                            own_baseline_term=terms.get("baseline_term"),
                        )
                    )
                for arm, group in r["score"]["signals"].items():
                    for field, d in group.items():
                        signals.append(dict(model=model, mode=mode, site=site, arm=arm, field=field, **d))
    return summary, choices, signals


def speed(models, proofs):
    for key in models:
        info = proofs[key]
        train = info["training"]
        target = info["evaluation"]
        t = target["speed"]
        v = t["metrics"]
        grad = v["duality"] or {}
        yield dict(
            model=key,
            parameters=train["parameters"],
            sites=train["sites"],
            cond_steps=train["schedules"]["conditional"]["steps"],
            joint_steps=train["schedules"]["joint"]["steps"],
            cond_years=train["schedules"]["conditional"]["years"],
            joint_years=train["schedules"]["joint"]["years"],
            conditional_wall_s=train["conditional"]["wall_s"],
            joint_wall_s=train["joint"]["wall_s"],
            train_cpu_h=sum(train[k]["cpu_s"] for k in plan.STAGES) / 3600,
            train_peak_mib=max(train[k]["peak_mib"] for k in plan.STAGES),
            eval_wall_s=target["wall_s"],
            cpu=t["cpu"],
            peak_mib=t["peak_mib"],
            **{
                k: v.get(k)
                for k in (
                    "strict_status",
                    "signed_status",
                    "strict_forward_s",
                    "signed_forward_s",
                    "reverse_s",
                    "jvp_s",
                    "negative_days",
                )
            },
            duality_pass=grad.get("passed"),
            duality_error=grad.get("error"),
            **t["hot_ranges"],
            **{mode + "_gap": t["terminal_gap"][mode] for mode in score.MODES},
        )


def admitted_groups(roster):
    sets = [tuple(s for s in release.candidates(k) if s in roster) for k in ("P1", "P2")]
    return score.groups(roster, *sets)


def comparison(models, roster):
    verify(models and set(models) <= set(MODELS), "unknown study")
    base = next(iter(models.values()))
    for rows in models.values():
        verify(tuple(rows) == tuple(roster), "different physical sites")
        for s in rows:
            verify(rows[s]["physical"] == base[s]["physical"], "unmatched physical archive")
    groups = admitted_groups(roster)
    counts, choices, signals = responses(models)
    rows = dict(
        MEANS=list(average(models, groups)),
        PAIRS=list(pairs(models, groups)),
        SITES=list(station_records(models, roster, groups)),
        PROBES=counts,
        CHOICES=choices,
        SIGNALS=signals,
    )
    return {k: v for k, v in rows.items() if v}


def read_one(root, key, release_digest):
    verify(key in MODELS, "unregistered network")
    cohort, model = key.split("-")

    def pin(stage):
        folder = run.successful(root, cohort, model, stage)
        return json.loads((folder / "complete.json").read_bytes())["report"]

    proof, curves = training.collect(root, cohort, model, pin("joint"))
    final, rows = evaluation.collect(root, cohort, model, proof, release_digest, pin("eval"), pin("speed"))
    return dict(training=proof, evaluation=final), curves, rows


def render(root, keys=MODELS):
    verify(keys and len(set(keys)) == len(keys) and set(keys) <= set(MODELS), "invalid comparison")
    _, digest = store.sealed(release.folder(root, "P3"))
    roster = run.data.Dataset(root, "P3", digest).roster
    models = {}
    proofs = {}
    traces = []
    plans = {}
    for key in keys:
        proof, curves, rows = read_one(root, key, digest)
        models[key] = rows
        proofs[key] = proof
        traces.extend(curves)
        cohort = key[:2]
        t = proof["training"]
        specs = (t["release"], t["prepare"], t["schedules"])
        verify(plans.setdefault(cohort, specs) == specs, "unmatched training schedule")
        print("verified", key, t["sites"], t["joint"]["final"]["weights"], flush=True)
    rows = comparison(models, roster)
    rows.update(HISTORY=traces, SPEED=list(speed(models, proofs)))
    data = {"LARGE_" + k + ".tsv": _table(v) for k, v in rows.items()}
    manifest = dict(
        method=evaluation.ev.contract(),
        contract=run.contract(root),
        sources=run.scripts(("large_training_report", "large_eval_report", "large_results")),
        release=digest,
        models=proofs,
        absent=[key for key in MODELS if key not in keys],
        tables={k: sha(v.encode("utf8")) for k, v in data.items()},
    )
    data["LARGE_MANIFEST.json"] = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    verify(not (args.preview and args.create), "preview is read-only")
    output = render(args.root, tuple(args.models))
    if args.preview:
        for k in ("LARGE_SPEED.tsv", "LARGE_PROBES.tsv", "LARGE_MEANS.tsv"):
            print(
                output[k]
                if k != "LARGE_MEANS.tsv"
                else "\n".join(
                    row
                    for row in output[k].splitlines()
                    if row.startswith("model") or ("\tstrict\t" in row and "\tlate\t" in row)
                )
            )
    else:
        files.output(bulk.HERE, output, create=args.create)
