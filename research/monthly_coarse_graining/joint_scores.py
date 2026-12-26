"""Station-balanced stock and increment diagnostics for fixed D7 endpoints."""

from collections import Counter

import numpy as np

from . import expand_baseline, large_eval_report
from . import joint_common as jc
from . import joint_eval as ev
from . import joint_fit as fit
from . import joint_plan as plan
from . import large_checkpoint as ck
from . import teacher50_store as store
from .delivery_capture import sha, verify

GROUPS = {
    "strict_old": plan.OLD[:6],
    "near_old": plan.OLD[6:],
    "old": plan.OLD,
    "extra": plan.EXTRA,
    "old_extra": plan.OLD + plan.EXTRA,
    "unseen": plan.UNSEEN,
    "new_unseen": plan.UNSEEN[1:],
    "hard": (plan.HARD,),
}
CONTRASTS = (("A", "M96"), ("S", "M96"), ("A", "S"), ("A", "B"), ("C", "A"), ("C", "M96"))
STOCK = ("AGB", "BGB")
METRICS = ("mae", "late_mae", "end_abs", "net1_mae", "net5_mae", "late_net_abs")


def metrics(physical, predicted):
    """50 year-ends, 50 annual changes and 46 overlapping 5-year changes, starting at zero."""
    for x in (physical, predicted):
        verify(x.shape == (50, 6) and np.isfinite(x).all(), "annual schema")
    out = {}
    for i, k in enumerate(STOCK):
        real = np.r_[0.0, physical[:, i]]
        sim = np.r_[0.0, predicted[:, i]]
        error = sim - real
        net = tuple(v[-1] - v[35] for v in (real, sim))
        one = np.diff(error)
        five = error[5:] - error[:-5]
        ye = error[1:]
        # Check the opening gap independently of the annual change series.
        np.testing.assert_allclose(net[1] - net[0], sum(one[35:]), atol=1e-10, rtol=0)
        row = dict(
            mae=abs(ye).mean(),
            bias=ye.mean(),
            early_mae=abs(ye[:35]).mean(),
            late_mae=abs(ye[35:]).mean(),
            late_bias=ye[35:].mean(),
            opening_bias=error[35],
            end_true=real[-1],
            end_pred=sim[-1],
            end_bias=error[-1],
            end_abs=abs(error[-1]),
            end_low=int(error[-1] < 0),
            net1_mae=abs(one).mean(),
            net5_mae=abs(five).mean(),
            late_net_true=net[0],
            late_net_pred=net[1],
            late_net_bias=net[1] - net[0],
            late_net_abs=abs(net[1] - net[0]),
            late_net_low=int(net[1] < net[0]),
            late_net1_mae=abs(one[35:]).mean(),
            late_net5_mae=abs(five[35:]).mean(),
        )
        out.update({f"{m}_{k}": v for m, v in row.items()})
    for i, k in enumerate(ev.COLUMNS[2:], start=2):
        error = predicted[:, i] - physical[:, i]
        out[f"mae_{k}"] = abs(error).mean()
        out[f"late_true_{k}"] = physical[35:, i].mean()
        out[f"late_pred_{k}"] = predicted[35:, i].mean()
        out[f"late_bias_{k}"] = error[35:].mean()
    return out


def read_panel(root, panel, model, proof, *, attempt=1):
    """Validate results only from the registered endpoint. Failures must not carry scored arrays."""
    path = root / jc.OUT / "eval" / f"{panel}-{model}-{attempt:02}"
    r, pin = jc.receipt(path, "forecast")
    link = r["model"]
    verify(
        link["model"] == model
        and r["panel"] == panel
        and tuple(r["sites"]) == ev.PANELS[panel]
        and tuple(r["columns"]) == ev.COLUMNS
        and tuple(r["process"]) == ev.PROCESS,
        "forecast roster or schema",
    )
    trained = {}
    if model == "M96":
        verify(link == dict(model="M96", step=1404, package=fit.PACKAGE), "D4 endpoint")
    else:
        _, run, _, history = fit.released(root, model, pin=link["release"])
        verify(
            link["network"] == run["last"]["network"]
            and link["step"] == fit.TOTAL
            and link["checkpoint"] == run["checkpoints"][str(fit.TOTAL)]
            and run["runtime"] == r["runtime"],
            "wrong trained endpoint",
        )
        trained = {a["key"][-1]: run["binding"]["panels"][a["key"][-1]] for a in history}
    pretrain = ev.exposure()
    for site, s in r["sites"].items():
        source, u = jc.use(root, site, pin=s["use"])
        verify(
            s["joint_fit"] == (site in trained)
            and trained.get(site, u) == u
            and s["pretrained_through"] == pretrain.get(site)
            and s["group"] == jc.group(site)
            and s["strict_pair"] == source["strict"]
            and s["njsc"] == source["njsc"]
            and tuple(s["modes"]) == tuple(ev.MODES)
            and source["runtime"] == r["runtime"],
            "exposure or provenance mismatch",
        )
        physical = ev.reference(root, source)
        for mode, item in s["modes"].items():
            call = item["call"]
            ok = large_eval_report.validate_call(call, "full", mode, source["params"])
            file = path / site / (mode + ".npz")
            verify(ok == bool(item["digest"]) == file.is_file(), "undocumented forecast")
            key = (site, model, mode)
            verify(key not in proof, "duplicate comparison")
            row = dict(
                site=site,
                usda=s["njsc"],
                group=s["group"],
                strict_pair=int(source["strict"]),
                model=model,
                mode=mode,
                d4_through=pretrain.get(site, ""),
                joint=int(site in trained),
                status=call["status"],
                reason=call.get("reason", ""),
                first_failure=call.get("first_failure_clock"),
                negative_days=call.get("negative_days"),
                call_s=call["call"]["wall_s"],
                wall_s=call["wall_s"],
            )
            data = proof[key] = dict(row=row, physical=physical, use=u, metrics=None)
            if not ok:
                continue
            saved = store.pkg.read_npz(file, item["digest"])
            obs, annual, process = (saved[k] for k in ("obs", "annual", "process"))
            large_eval_report.observations(obs, call)
            gpp = obs[:, 0]
            negative = np.flatnonzero(gpp < 0)
            row.update(
                minimum_gpp=float(gpp.min()),
                negative_sum=float(gpp[negative].sum()),
                first_negative_clock=int((negative[0] + 1) * 48) if negative.size else None,
            )
            np.testing.assert_array_equal(annual, ev.core.annual(obs))
            verify(process.shape == (50, 4, 2) and np.isfinite(process).all(), "process years")
            verify(item["error"] == expand_baseline.errors(annual[:, :2], physical[:, :2]), "stock score replay")
            if model == "M96" and source["provider"] == jc.D6:
                verify(item["prior_control"] == ev.d6_match(site, mode, physical, annual), "frozen baseline drift")
            scores = metrics(physical, annual)
            for i, label in enumerate(ev.PROCESS):
                scores[f"mae_{label}"] = process[:, i, 0].mean()
                scores[f"late_mae_{label}"] = process[35:, i, 0].mean()
                scores[f"late_bias_{label}"] = process[35:, i, 1].mean()
            data.update(metrics=scores, annual=annual, process=process)
    return dict(release=pin, wall_s=r["wall_s"], cpu_s=r["cpu_s"], peak_mib=r["peak_mib"])


def comparison(proof, sites, models, mode):
    """Use one shared set for every model and separate counts for each."""
    available = {}
    for site in sites:
        entries = [proof[site, m, mode] for m in models]
        verify(len({x["use"] for x in entries}) == 1, "unequal reference station")
        available[site] = {m for m, x in zip(models, entries, strict=True) if x["metrics"] is not None}
    return [s for s in sites if len(available[s]) == len(models)], Counter(m for v in available.values() for m in v)


def summaries(proof, groups=GROUPS, models=ev.MODELS):
    rows, differences = [], []
    for group, sites in groups.items():
        for mode in ev.MODES:
            shared, counts = comparison(proof, sites, models, mode)
            for model in models:
                attempted = [proof[s, model, mode]["row"] for s in sites]
                cohort = [proof[s, model, mode]["metrics"] for s in shared]
                row = dict(
                    group=group,
                    mode=mode,
                    model=model,
                    registered=len(sites),
                    success=counts[model],
                    common=len(shared),
                    used_d4=sum(x["d4_through"] != "" for x in attempted),
                    used_joint=sum(x["joint"] for x in attempted),
                    shared_sites="|".join(shared),
                )
                if shared:
                    for k in cohort[0]:
                        aggregator = sum if "_low_" in k else np.mean
                        row[k] = aggregator([v[k] for v in cohort])
                rows.append(row)
            if not shared:
                continue
            for new, old in CONTRASTS:
                if new not in models or old not in models:
                    continue
                for label in STOCK:
                    for metric in METRICS:
                        k = metric + "_" + label
                        d = np.array(
                            [proof[s, new, mode]["metrics"][k] - proof[s, old, mode]["metrics"][k] for s in shared]
                        )
                        loo = (d.sum() - d) / (len(d) - 1) if len(d) > 1 else None
                        differences.append(
                            dict(
                                group=group,
                                mode=mode,
                                model=new,
                                against=old,
                                metric=metric,
                                stock=label,
                                n=len(d),
                                better=int(sum(d < 0)),
                                worse=int(sum(d > 0)),
                                delta_mean=d.mean(),
                                delta_median=np.median(d),
                                omit_one_min=loo.min() if loo is not None else None,
                                omit_one_max=loo.max() if loo is not None else None,
                            )
                        )
    return rows, differences


def audit_fits(root, arms=fit.ARMS):
    result, details = [], {}
    for arm in arms:
        path, r, token, history = fit.released(root, arm)
        info = r["binding"]
        pools = fit.pools(arm, {s: jc.use(root, s, pin=pin)[0] for s, pin in info["panels"].items()})
        steps = fit.draw(pools[0], 0) + fit.draw(pools[1], 1)
        verify(
            [list(x) for x in steps] == info["order"]
            and [list(p) for p in pools] == info["pools"]
            and r["updates_here"] == (fit.FORK if arm == "C" else fit.TOTAL)
            and info["learn_soil"] == (arm != "B")
            and all(row["days"] == jc.DAYS for row in history),
            "training coverage",
        )
        for n, stamp in r["checkpoints"].items():
            folder = path / ck.name(int(n))
            data, _ = store.sealed(folder, stamp)
            verify(
                data["step"] == int(n)
                and data["history"] == ck.fingerprint(history[: int(n)])
                and data["signature"] == r["signature"],
                "history mismatch",
            )
            for k in ("network", "adam"):
                verify(sha((folder / (k + ".npz")).read_bytes()) == data[k], "checkpoint bytes")
        details[arm] = dict(data=r, updates=history)
        updates = history[-r["updates_here"] :]
        tail = updates[1:]
        result.append(
            dict(
                model=arm,
                release=token,
                git=r["git"],
                endpoint=r["last"]["network"],
                n_first=len(pools[0]),
                n_second=len(pools[1]),
                updates=r["updates_here"],
                terminal_step=len(history),
                soil_norm=history[-1]["soil_norm"],
                joint_days=jc.DAYS,
                last_window_loss=np.mean([x["loss"] for x in history[-fit.FORK :]]),
                max_carbon=max(x["summary"][7] for x in history),
                neg_days=sum(x["summary"][8] for x in updates),
                cpu_s=r["cpu_s"],
                wall_s=r["wall_s"],
                wait_s=r["wait"],
                peak_mib=r["peak_mib"],
                update_median_s=np.median([x["wall_s"] for x in tail]),
                grad_median_s=np.median([x["compute"]["wall_s"] for x in tail]),
            )
        )
    if "C" in details:
        a, c = (details[m] for m in ("A", "C"))
        verify(c["updates"][: fit.FORK] == a["updates"][: fit.FORK], "fork history")
        stamps = []
        for model in ("A", "C"):
            r = details[model]["data"]
            step = fit.FORK
            folder = root / jc.OUT / "fit" / f"{model}-01" / ck.name(step)
            stamps.append(store.sealed(folder, r["checkpoints"][str(step)])[0])
        verify(all(stamps[0][k] == stamps[1][k] for k in ("network", "adam", "history")), "unmatched fork bytes")
    return result
