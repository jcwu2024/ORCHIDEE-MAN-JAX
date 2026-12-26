"""D8 paired contrasts. Neither a rejection nor a station with the wrong role may silently disappear."""

from itertools import combinations

import numpy as np

from . import joint_common as jc
from . import joint_eval as ev
from . import joint_plan as plan
from . import joint_results as report
from . import joint_scores as scores
from . import net5_common as study
from . import net5_eval as run
from . import teacher50_store as store
from .delivery_capture import sha, verify

SOURCES = (*run.SOURCES, "joint_results", "net5_scores")
MODELS = ("C", "G")
ERRORS = ("mae", "net5_mae", "late_net_abs")
SENSITIVE = ("143.0-079.0", "219.0-087.0", plan.HARD)


def cohorts():
    strict = {r["site"] for r in study.table("USE") if r["original_pass"] == "1"}
    groups = dict(
        train=study.TRAIN,
        old=plan.OLD,
        added=plan.EXTRA,
        train_strict=tuple(s for s in study.TRAIN if s in strict),
        train_method=tuple(s for s in study.TRAIN if s not in strict),
        unseen=plan.UNSEEN,
        new4=plan.UNSEEN[1:],
        hard=(plan.HARD,),
    )
    for size in (1, 2, 3):
        for omit in combinations(SENSITIVE, size):
            if omit == (plan.HARD,):
                continue  # Already the prespecified new4 group.
            label = "omit_" + "_".join(x[:3] for x in omit)
            groups[label] = tuple(x for x in plan.UNSEEN if x not in omit)
    return groups


def read(root, attempt, pin):
    folder = root / study.OUT / f"forecast-{attempt:02}"
    r, token = study.receipt(folder, "forecast", run.SOURCES, pin)
    link = r["model"]
    _, expected, _ = run.endpoint(root, link["attempt"], link["release"])
    proof = {}
    verify(
        expected == link and run.controls(root, proof) == r["control"] and tuple(r["sites"]) == jc.SITES, "endpoints"
    )
    samples, pins = study.uses(root, jc.SITES, r["runtime"])
    seen = ev.exposure()
    baseline = {(x["site"], x["mode"]): x for x in study.table("SCORES") if x["model"] == "C"}
    for s, info in r["sites"].items():
        source = samples[s]
        verify(
            info["use"] == pins[s]
            and info["training"] == (s in study.TRAIN)
            and info["d4"] == seen.get(s)
            and tuple(info["modes"]) == ev.MODES,
            "station role",
        )
        ref = ev.reference(root, source)
        for mode, item in info["modes"].items():
            prior = proof[s, "C", mode]
            verify(
                prior["use"] == pins[s] and prior["row"]["status"] == baseline[s, mode]["status"], "old score identity"
            )
            np.testing.assert_array_equal(prior["physical"], ref)
            for k, v in (prior["metrics"] or {}).items():
                np.testing.assert_allclose(v, float(baseline[s, mode][k]), atol=1e-11, rtol=1e-12)
            call = item["call"]
            ok = ev.large_eval_report.validate_call(call, "full", mode, source["params"])
            path = folder / s / (mode + ".npz")
            verify(ok == bool(item["digest"]) == path.is_file(), "failed call has trajectory")
            row = dict(
                site=s,
                usda=source["njsc"],
                group=jc.group(s),
                strict_pair=int(source["strict"]),
                model="G",
                mode=mode,
                d4_through=seen.get(s, ""),
                joint=int(info["training"]),
                status=call["status"],
                reason=call.get("reason", ""),
                first_failure=call.get("first_failure_clock"),
                negative_days=call["negative_days"],
                call_s=call["call"]["wall_s"],
                wall_s=call["wall_s"],
            )
            record = proof[s, "G", mode] = dict(row=row, physical=ref, use=pins[s], metrics=None)
            if ok:
                data = store.pkg.read_npz(path, item["digest"])
                obs, annual, process = (data[k] for k in ("obs", "annual", "process"))
                ev.large_eval_report.observations(obs, call)
                np.testing.assert_array_equal(annual, ev.core.annual(obs))
                verify(process.shape == (50, 4, 2) and np.isfinite(process).all(), "process arrays")
                neg = np.flatnonzero(obs[:, 0] < 0)
                row.update(
                    minimum_gpp=float(obs[:, 0].min()),
                    negative_sum=float(obs[neg, 0].sum()),
                    first_negative_clock=int((neg[0] + 1) * 48) if len(neg) else None,
                )
                record.update(annual=annual, process=process, metrics=scores.metrics(ref, annual))
    return proof, r, token


def groups(proof, cohorts):
    result = []
    for name, sites in cohorts.items():
        verify(sites and len(sites) == len(set(sites)), "cohort duplicates")
        for mode in ev.MODES:
            shared, counts = scores.comparison(proof, sites, MODELS, mode)
            for metric in ERRORS:
                for stock in scores.STOCK:
                    k = metric + "_" + stock
                    row = dict(
                        group=name,
                        mode=mode,
                        metric=metric,
                        stock=stock,
                        n=len(sites),
                        C_ok=counts["C"],
                        G_ok=counts["G"],
                        common=len(shared),
                    )
                    if shared:
                        c, g = (np.array([proof[s, m, mode]["metrics"][k] for s in shared]) for m in MODELS)
                        d = g - c
                        row.update(
                            C=c.mean(),
                            G=g.mean(),
                            delta=d.mean(),
                            median_delta=np.median(d),
                            better=int(sum(d < 0)),
                            worse=int(sum(d > 0)),
                            equal=int(sum(d == 0)),
                            change_pct=100 * d.mean() / c.mean() if c.mean() > 0 else None,
                        )
                        if metric == "late_net_abs":
                            for m in MODELS:
                                bias = np.array(
                                    [proof[s, m, mode]["metrics"]["late_net_bias_" + stock] for s in shared]
                                )
                                row[m + "_bias"] = bias.mean()
                                row[m + "_low"] = int(sum(bias < 0))
                    row["sites"] = "|".join(shared)
                    result.append(row)
    return result


def decision(summary, failures):
    """Implement the pre-registered joint decision and disclose single-site sensitivity."""
    by = {(r["group"], r["metric"], r["stock"]): r for r in summary if r["mode"] == "strict"}

    def growth(group):
        return all(
            row["common"] and row["delta"] < 0 for row in (by[group, m, k] for m in ERRORS[1:] for k in scores.STOCK)
        )

    checks = {
        group: growth(group)
        for group in (
            "unseen",
            "new4",
            "omit_143",
            "omit_219",
            "omit_143_219",
            "omit_143_323",
            "omit_219_323",
            "omit_143_219_323",
        )
    }
    stocks = {
        group: all(row["common"] and row["G"] <= 1.05 * row["C"] for row in (by[group, "mae", k] for k in scores.STOCK))
        for group in ("train", "unseen")
    }
    stable = all(checks[group] == checks["unseen"] for group in ("new4", "omit_143", "omit_219"))
    keep = bool(checks["unseen"] and all(stocks.values()) and not failures)
    return dict(
        default_candidate=keep,
        growth=checks,
        stocks_within_5pct=stocks,
        new_strict_failures=failures,
        stable_on_three_single_omissions=stable,
    )


def contrast(proof):
    pairs, sites, failures = [], [], []
    for s in jc.SITES:
        for mode in ev.MODES:
            a, b = (proof[s, m, mode] for m in MODELS)
            if mode == "strict" and a["metrics"] is not None and b["metrics"] is None:
                failures.append(s)
            row = dict(
                site=s,
                group=jc.group(s),
                mode=mode,
                strict_pair=a["row"]["strict_pair"],
                C_status=a["row"]["status"],
                G_status=b["row"]["status"],
            )
            for m, entry in zip(MODELS, (a, b), strict=True):
                out = dict(entry["row"], method_pass=1)
                if entry["metrics"] is not None:
                    out.update({k: v for k, v in entry["metrics"].items() if k.endswith(("_AGB", "_BGB"))})
                    v = entry["process"][:4, :, 0].mean(0)
                    for i, key in enumerate(ev.PROCESS):
                        out["early4_mae_" + key] = v[i]
                    out["late_NPP"] = entry["annual"][35:, 3].mean()
                    out["late_ref_NPP"] = entry["physical"][35:, 3].mean()
                sites.append(out)
            if a["metrics"] is not None and b["metrics"] is not None:
                for metric in ERRORS:
                    for k in scores.STOCK:
                        field = metric + "_" + k
                        row[field + "_delta"] = b["metrics"][field] - a["metrics"][field]
            pairs.append(row)
    return pairs, sites, failures


def collect(root, attempt, pin):
    proof, forecast, token = read(root, attempt, pin)
    pairs, sites, failures = contrast(proof)
    summary = groups(proof, cohorts())
    verdict = decision(summary, failures)
    tables = dict(SITES=sites, PAIRS=pairs, GROUPS=summary, ANNUAL=list(report.annual_rows(proof)))
    verify(
        len(sites) == 76 and len(pairs) == 38 and len(tables["ANNUAL"]) == 50 * sum(s["status"] == "ok" for s in sites),
        "incomplete score ledger",
    )
    return {k: report.tsv(v) for k, v in tables.items()}, dict(
        forecast=token, attempt=attempt, model=forecast["model"], control=forecast["control"], decision=verdict
    )


def publish(args, record):
    tables, binding = collect(args.root, args.forecast_attempt, args.forecast_pin)
    record.update(binding, tables={})
    for name, raw in tables.items():
        with (args.output / f"NET5_{name}.tsv").open("xb") as f:
            f.write(raw)
        record["tables"][name] = dict(rows=len(raw.splitlines()) - 1, bytes=len(raw), sha256=sha(raw))
    print(binding["decision"], flush=True)


if __name__ == "__main__":
    cli = jc.parser(__doc__)
    cli.add_argument("--forecast-attempt", type=int, choices=range(1, 10), default=1)
    cli.add_argument("--forecast-pin", required=True)
    study.job(cli.parse_args(), "report", SOURCES, publish)
