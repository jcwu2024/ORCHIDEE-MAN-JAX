"""Audit D17 scale summaries and paired forward receipts offline. No teacher arrays or JAX."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from . import loss_stats as ls
from . import plan, route, speed, split
from .split import require, sha

JOB = "17844620"
REV = "c48fbfd1b3637759362085e3436cdf2fc5956288"
RELEASE = "abd2339250fd1ef453068bcb79ca12c931528999a78b60e811e7377dfa480d79"
BASE = "loss-scale-01"
GROUPS_CN = ("水热状态", "水热交换", "碳通量", "年末存量", "逐年净增")
LABELS_CN = (
    "日末土壤体积含水率",
    "日末土温",
    "日末根权",
    "日末分层供水权重",
    "日末冠层储水",
    "日末雪水当量",
    "根系供水",
    "地表比湿",
    "分层湿润度",
    "分层土温",
    "地表温度",
    "生长供水",
    "湿冠层蒸发",
    "裸土蒸发",
    "蒸腾",
    "径流",
    "排水",
    "总初级生产力",
    "净初级生产力",
    "维持呼吸",
    "生长呼吸",
    "地上活体存量",
    "地下活体存量",
    "地上活体年净增",
    "地下活体年净增",
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified_run(home, pilot):
    trial = home / "optimize-gpu-01/evidence/speed-r12-17842227-32-nested/trial.json"
    require(digest(trial) == ls.TRIAL, "diagnostic changed")
    gpu = json.loads(trial.read_bytes())
    require(gpu["stats"] == digest(home / "review/cpu-01/normalization.json"), "input stats changed")
    by_key = {
        tuple(k): {x: r[x][i] for x in ("teacher", "reference", "components", "prediction")}
        for r in gpu["rows"]
        for i, k in enumerate(r["updated"])
    }
    require(len(by_key) == 64 and sha(route.encode(list(by_key))) == speed.WORK, "r12 donors")
    panel = [list(by_key)[i] for i in ls.PILOT] if pilot else list(by_key)
    keys = sorted(panel) if pilot else list(plan.population())
    reg = json.loads((home / "deploy/r14/registration.json").read_bytes())["release"]
    require(reg["overlay"] == REV and reg["data_sha256"] == RELEASE and reg["split"] == split.PIN, "release")
    train = route.read(home / "routes", "train", RELEASE)
    require(set(panel) <= set(keys) and {k[0] for k in keys} <= train.keys(), "train only")
    root = home / BASE / "evidence" / ("loss-mini-r14" if pilot else "loss-targets-" + JOB)
    binding = dict(
        code=REV,
        trial=ls.TRIAL,
        job="" if pilot else JOB,
        pilot=pilot,
        config=ls.SIGNATURE,
        route=RELEASE,
        split=split.PIN,
        order=sha(route.encode(keys)),
        input=gpu["stats"],
        compare=sha(route.encode(panel)),
        training=False,
        updates=0,
    )
    return root, train, binding, keys, panel, by_key, gpu["initial"]


def targets(root, train, binding, keys):
    stats = ls.read_result(root, "targets")
    require(stats["binding"] == binding and stats["requested"] == len(keys), "target identity")
    parts, receipts, valid, unsupported = [], [], [], []
    for i in range(1 if binding["pilot"] else ls.RANKS):
        part = ls.read_result(root, f"part-{i}")
        fn = root / f"part-{i}.npz"
        require(part["binding"] == binding and part["rank"] == i and digest(fn) == part["arrays"], "worker")
        with np.load(fn, allow_pickle=False) as z:
            # No need to replay half-hour fields or re-sort the large quantile reservoir.
            parts.append([z[k] for k in ("moments", "annual", "origin")])
        valid.extend(tuple(k) for k in part["keys"])
        receipts.extend(part["receipts"])
        unsupported.extend(part["unsupported"])
    require(
        unsupported == stats["unsupported"]
        and sorted(valid + [tuple(k[:2]) for k in unsupported]) == keys
        and valid == sorted(valid),
        "denominator",
    )
    require(len(valid) == stats["support"] and len(set(x[0] for x in valid)) == stats["distinct_stations"], "coverage")
    require(
        receipts == [train[s]["row"]["windows"][(y - 1961) // 5]["receipt"] for s, y in valid]
        and sha(route.encode(receipts)) == stats["receipts"],
        "teacher provenance",
    )
    moments, annual, origin = [np.concatenate(rows) for rows in zip(*parts, strict=True)]
    n, mean, ss, low, high, zeros = moments.transpose(2, 0, 1)
    mu = (n * mean).sum(0) / n.sum(0)
    sd = np.sqrt((ss + n * (mean - mu) ** 2).sum(0) / n.sum(0))
    b, weak = ls.select_sd(sd)
    for i, (item, (key, unit, axis, a)) in enumerate(zip(stats["items"], ls.ITEMS, strict=True)):
        require((item["name"], item["unit"], item["axes"], item["A"]) == (key, unit, axis, a), "schema")
        require(
            item["n"] == len(valid) * ls.expected(axis) == n[:, i].sum() and item["fallback"] == weak[i], "count/guard"
        )
        np.testing.assert_allclose(
            [item["mean"], item["sd"], item["B"], item["zero_fraction"]],
            [mu[i], sd[i], b[i], zeros[:, i].sum() / item["n"]],
            atol=1e-13,
            rtol=1e-12,
        )
        require(item["minimum"] == low[:, i].min() and item["maximum"] == high[:, i].max(), "range")
        require(
            item["quantile_exact"] == (i >= 21)
            and item["quantile_count"] == len(valid) * (5 if i >= 21 else ls.SAMPLE),
            "quantile denominator",
        )
        q = [item[f"p{k:02d}"] for k in ls.PERCENT]
        require(
            [item["minimum"], *q, item["maximum"]] == sorted([item["minimum"], *q, item["maximum"]]), "quantile order"
        )
        if i >= 21:
            np.testing.assert_allclose(q, np.percentile(annual[:, :, i - 21], ls.PERCENT), atol=1e-12, rtol=1e-12)
    prev = np.concatenate((origin[:, None, :], annual[:, :-1, :2]), axis=1)
    np.testing.assert_allclose(annual[:, :, :2] - prev, annual[:, :, 2:], atol=1e-13)
    joins, max_join = 0, None
    for i, (s, y) in enumerate(valid):
        if i and valid[i - 1] == (s, y - 5):
            np.testing.assert_allclose(origin[i], annual[i - 1, -1, :2], rtol=0, atol=1e-8)
            max_join = max(max_join or 0, float(np.max(np.abs(origin[i] - annual[i - 1, -1, :2]))))
            joins += 1
    require(
        joins == stats["joins"] and max_join == stats["max_join"] and stats["years"] == 5 * len(valid), "year joins"
    )
    if not binding["pilot"] and not unsupported:
        require(joins == 4815 and len(valid) == 5350, "all ten windows")
        panel = annual.reshape(535, 50, 4)
        np.testing.assert_allclose(np.diff(panel[:, :, :2], axis=1), panel[:, 1:, 2:], atol=1e-8, rtol=0)
        np.testing.assert_allclose(panel.sum(1)[:, 2:], panel[:, -1, :2], rtol=0, atol=1e-8)
        for i, (name, *_) in enumerate(ls.ITEMS[-4:]):
            v = stats["annual"][name]
            np.testing.assert_allclose(
                v["station"]["between_sd"] ** 2 + v["year"]["between_sd"] ** 2 + v["after_site_and_year_sd"] ** 2,
                np.var(panel[:, :, i]),
                rtol=1e-10,
                atol=1e-12,
            )
    return stats, {k: (o, a) for k, o, a in zip(valid, origin, annual, strict=True)}


def paired(root, stats, saved, binding, panel, ref, initial):
    comparison = ls.read_result(root, "comparison")
    require(comparison["binding"] == binding and comparison["names"] == list(ls.NAMES), "groups")
    scales = np.array([[item[k] for item in stats["items"]] for k in ("A", "B")])
    rows = []
    for i in range(1 if binding["pilot"] else ls.RANKS):
        r = ls.read_result(root, f"forward-{i}")
        require(
            r["binding"] == binding
            and r["initial"] == initial
            and r["input_stats"] == binding["input"]
            and r["updates"] == 0,
            "not matched",
        )
        rows.extend(r["rows"])
    require(sorted(tuple(r["key"]) for r in rows) == sorted(panel), "panel denominator")
    good = [r for r in rows if "failed" not in r]
    require(len({r["key"][0] for r in good}) == comparison["sites"], "station denominator")
    require(len(good) == comparison["effective"] and len(rows) == comparison["requested"], "coverage")
    require([r for r in rows if "failed" in r] == comparison["failures"], "failure accounting")
    for r in good:
        k = tuple(r["key"])
        start, teacher = saved[k]
        np.testing.assert_allclose(start, r["origin"], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(r["truth"], ref[k]["reference"])
        np.testing.assert_array_equal(r["truth"], teacher[:, :2])
        z = (ls.years(start, r["stock"]) - teacher)[None, :, :] / scales[:, None, -4:]
        # Independent direct expression for the robust loss over each of the five years.
        np.testing.assert_allclose(
            (np.hypot(z, 1) - 1).mean(1), np.asarray(r["values"])[:, -4:], atol=1e-10, rtol=1e-10
        )
        require(
            r["delta_stock"] == speed.maximum(r["stock"], ref[k]["prediction"])
            and r["delta_A"] == speed.maximum(r["groups"][0], ref[k]["components"])
            and max(r["balance"]) < 1e-8,
            "GPU comparison or balance",
        )
    for field, detail in (("vs_r12_A", "delta_A"), ("vs_r12_stock", "delta_stock"), ("public_A", "public_delta")):
        require(comparison[field] == max(r[detail] for r in good), field)
    values = np.array([v["values"] for v in good])
    groups = np.stack([values[:, :, a:b].mean(2) for a, b in ls.SLICES], axis=-1)
    np.testing.assert_allclose(groups, [v["groups"] for v in good], rtol=1e-12, atol=1e-13)
    for i, name in enumerate(("A", "B")):
        means = groups[:, i].mean(0)
        np.testing.assert_allclose(comparison[name]["items"], values[:, i].mean(0))
        np.testing.assert_allclose(comparison[name]["groups"], means)
        np.testing.assert_allclose(comparison[name]["fractions"], means / means.sum())
        np.testing.assert_allclose(comparison[name]["total"], 0.2 * means.sum())
    return comparison, dict(
        smaller_B=(groups[:, 1] < groups[:, 0]).sum(0).tolist(),
        larger_B=(groups[:, 1] > groups[:, 0]).sum(0).tolist(),
        paired_max=float(np.max([r["public_delta"] for r in good])),
        matching_GPU=sum(max(r["delta_A"], r["delta_stock"]) <= speed.TOL for r in good),
    )


def check(home, pilot):
    root, train, binding, keys, panel, by_key, initial = verified_run(home, pilot)
    stats, saved = targets(root, train, binding, keys)
    comp, extra = paired(root, stats, saved, binding, panel, by_key, initial)
    require(extra["matching_GPU"] == comp["within_r12_tolerance"], "GPU count")
    return stats, comp, extra


def dispersion(home, stats):
    """Partition per-variable variance using only sealed window moments, never model errors."""
    require(stats["support"] == stats["requested"] == 5350 and not stats["unsupported"], "balanced full panel only")
    root = home / BASE / "evidence" / ("loss-targets-" + JOB)
    parts = []
    for i in range(ls.RANKS):
        path = root / f"part-{i}.npz"
        require(digest(path) == ls.read_result(root, f"part-{i}")["arrays"], "moment source")
        with np.load(path, allow_pickle=False) as f:
            parts.append(f["moments"][:, :, :3])
    n, mu, ss = np.concatenate(parts).transpose(2, 0, 1)
    require(np.all(n == n[0]), "uneven coverage")
    total = np.array([v["sd"] for v in stats["items"]])
    site = mu.reshape(535, 10, -1)
    between = site.mean(1).var(0)
    within = np.mean(ss / n, axis=0)
    station = within + site.var(1).mean(0)
    np.testing.assert_allclose(total**2, between + station, rtol=2e-11, atol=1e-14)
    for j in range(21, 25):
        record = stats["annual"][ls.ITEMS[j][0]]
        np.testing.assert_allclose(
            [between[j], station[j]], [record["station"]["between_sd"] ** 2, record["station"]["within_rms_sd"] ** 2]
        )
    rows = [
        ["目标", "name", "A", "overall_sd", "between_site_var_fraction", "within_site_rms_sd", "within_window_rms_sd"]
    ]
    for i, item in enumerate(stats["items"]):
        rows.append(
            [
                LABELS_CN[i],
                item["name"],
                item["A"],
                total[i],
                between[i] / total[i] ** 2 if total[i] else "",
                np.sqrt(station[i]),
                np.sqrt(within[i]),
            ]
        )
    return ("\n".join("\t".join(map(str, row)) for row in rows) + "\n").encode("utf-8-sig")


def tables(stats, comp):
    def tsv(rows):
        stream = io.StringIO()
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        return stream.getvalue().encode("utf-8-sig")

    items = []
    summary = []
    for g, (lo, hi) in enumerate(ls.SLICES):
        a, b = comp["A"], comp["B"]
        summary.append(
            dict(
                组别=GROUPS_CN[g],
                group=ls.NAMES[g],
                windows=comp["effective"],
                A=a["groups"][g],
                A_share=a["fractions"][g],
                B=b["groups"][g],
                B_share=b["fractions"][g],
            )
        )
        for i in range(lo, hi):
            t = stats["items"][i]
            items.append(
                dict(
                    组别=GROUPS_CN[g],
                    变量=LABELS_CN[i],
                    group=ls.NAMES[g],
                    name=t["name"],
                    unit=t["unit"],
                    axes=t["axes"],
                    n=t["n"],
                    mean=t["mean"],
                    sd=t["sd"],
                    A=t["A"],
                    B=t["B"],
                    sd_over_A=t["sd_over_A"],
                    A_over_sd=t["A_over_sd"],
                    **{
                        k: v
                        for k, v in t.items()
                        if k not in {"name", "unit", "axes", "n", "mean", "sd", "A", "B", "sd_over_A", "A_over_sd"}
                    },
                    panel_A=a["items"][i],
                    panel_B=b["items"][i],
                    A_total_share=a["items"][i] / (hi - lo) * 0.2 / a["total"],
                    B_total_share=b["items"][i] / (hi - lo) * 0.2 / b["total"],
                )
            )
    annual = []
    for i in range(21, 25):
        name = ls.ITEMS[i][0]
        v = stats["annual"][name]
        annual.append(
            dict(
                变量=LABELS_CN[i],
                name=name,
                sd=v["total_sd"],
                between_station_sd=v["station"]["between_sd"],
                within_station_rms_sd=v["station"]["within_rms_sd"],
                between_year_sd=v["year"]["between_sd"],
                within_year_rms_sd=v["year"]["within_rms_sd"],
                residual_sd=v.get("after_site_and_year_sd"),
                **{
                    f"{k}_{f}": v["bands"].get(k, {}).get(f)
                    for k in ("1-5", "6-15", "16-35", "36-50")
                    for f in ("n", "mean", "sd")
                },
            )
        )
    return {"targets.tsv": tsv(items), "groups.tsv": tsv(summary), "annual.tsv": tsv(annual)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--save", action="store_true", help="write derived tables into a fresh campaign subdirectory")
    args = p.parse_args()
    s, c, extra = check(args.root, args.pilot)
    if args.save:
        folder = args.root / BASE / ("mini" if args.pilot else "tables")
        folder.mkdir(exist_ok=False)
        for k, raw in tables(s, c).items():
            ls.atomic_file(folder / k, raw)
        if not args.pilot and not s["unsupported"]:
            ls.atomic_file(folder / "dispersion.tsv", dispersion(args.root, s))
        ls.write_result(folder, "summary", dict(targets=s, comparison=c, paired=extra))
    print(json.dumps(dict(support=s["support"], years=s["years"], joins=s["joins"], panel=c["effective"], **extra)))
