"""Audit sealed B3 observations and summarize errors with equal station weight."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

MODES = ("short", "extended")
SEEDS = (43, 71)
ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
LONG = frozenset(
    (
        "021.0-111.0",
        "189.0-093.0",
        "313.0-079.0",
        "273.0-109.0",
        "115.0-123.0",
        "331.0-067.0",
        "009.0-087.0",
        "193.0-079.0",
    )
)
SAMPLE = ("021.0-111.0", "249.0-111.0")
DAYS = 2190
STEPS = DAYS * 48
GATE = 1e-8
PROTOCOL = "c0fe2c64217fb3377dde751a412d6e1c0c258f5097c8488ae6fdee7244140fd0"
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
CHECKPOINTS = {
    ("short", 43): "16ad4a9530970416bae5fe428d5787849d23b39505a3abd49d6923bbd6bf9d9b",
    ("short", 71): "85dd191fd4e42680a2d02bcb40ffa2803722b49dc876767c4e6172e24b20cba4",
    ("extended", 43): "bc824e2b74ff0529ed069f368dbf63999b3672dc969afe566d7fd5789251f27d",
    ("extended", 71): "ae82226fda7f4cd790febd5946709401436450433282265b58ba9c1b713d5619",
}
PERIODS = {
    "supply": ("dark", "dry", "low", "middle", "high"),
    "clock": ("lit_01_12", "lit_13_24", "lit_25_36", "lit_37_48"),
    "joint": ("both_wet", "only_teacher", "only_hybrid", "neither"),
}
TABLES = {
    "targets": ("mode", "seed", "site", "arm", "kind"),
    "layers": ("mode", "seed", "site", "arm", "kind", "layer"),
    "supply": ("mode", "seed", "site", "arm"),
    "periods": ("mode", "seed", "site", "arm", "kind", "group"),
    "response": ("mode", "seed", "site", "arm"),
    "scores": ("mode", "seed", "site"),
    "failures": ("mode", "seed", "site", "arm"),
}
IDENTIFIERS = frozenset(("mode", "site", "arm", "cohort", "kind", "group", "reason"))
INT_FIELDS = frozenset(
    (
        "seed",
        "layer",
        "day_count",
        "light_steps",
        "both_wet_steps",
        "light_switch_count",
        "both_photo_steps",
        "both_photo_days",
        "steps",
    )
)
RESPONSE_VARS = ("supply", "qsurf", "GPP", "Ra", "AGB", "BGB")


def require(value, description):
    if not value:
        raise ValueError(description)


def close(a, b, description):
    if a is None or b is None:
        require(a is b, (description, a, b))
    else:
        require(math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), (description, a, b))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    require(digest(path) == expected, f"changed input: {path}")
    return path


def read_json(path, expected=None):
    if expected is not None:
        checked(path, expected)
    return json.loads(path.read_text(encoding="utf8"))


def read_rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        rows = []
        for row in csv.DictReader(stream, delimiter="\t"):
            parsed = {}
            for k, v in row.items():
                if k in IDENTIFIERS:
                    parsed[k] = v
                elif not v:
                    parsed[k] = None
                else:
                    parsed[k] = int(v) if k in INT_FIELDS else float(v)
                    require(math.isfinite(parsed[k]), f"nonfinite {path}: {k}")
            rows.append(parsed)
        return rows


def key(row, fields):
    return tuple(row[f] for f in fields)


def index(rows, fields):
    indexed = {key(row, fields): row for row in rows}
    require(len(rows) == len(indexed), f"duplicate {fields}")
    return indexed


def cohort(site):
    return "long8" if site in LONG else "other50"


def checked_sources(source, folder):
    for module, sha in source.items():
        checked(folder / (module + ".py"), sha)


def source_roster(root, selection):
    base = root / "outputs/research/monthly_coarse_graining"
    path = base / "scaling_round1_3fed736e/cohorts"
    require(read_json(path / "complete.json") == selection["short"], "cohort seal")
    record = read_json(path / "run.json", selection["short"]["run"])
    checked(path / "cohorts.tsv", selection["short"]["cohorts"])
    sites = record["sets"]["expanded"]["ordered_sites"]
    require(len(sites) == len(set(sites)) == 58 and LONG <= set(sites), "expanded roster")
    original = read_json(base / "shared_20261219/long_labels/manifest.json", selection["original_long"])
    extension = base / "scaling_round2_dbca2c43/long_ext"
    added = read_json(extension / "long-ext.json", selection["extension"])
    checked(extension / "selection.json", selection["selection"])
    long_sites = {s for s, r in original["sites"].items() if r["status"] == "ok"}
    long_sites.update(r["site"] for r in added["rows"] if r["status"] == "admitted")
    require(long_sites == LONG, "24-year admitted roster")
    rows = {r["site"]: r for r in record["rows"] if r["status"] == "admitted"}
    require(set(rows) == set(sites), "admitted roster")
    sources = {}
    for site, row in rows.items():
        folder = root / record["roots"][row["pool"]] / row["folder"]
        checked(folder / "receipts" / (site + ".json"), row["case_receipt"])
        checked(folder / "label-receipts" / (site + ".json"), row["receipt"])
        case = read_json(folder / "cases" / site / "case.json", row["case"])
        labels = read_json(folder / "labels" / site / "run.json", row["report"])
        require(labels["origin"]["case"] == row["case"] and labels["days"] == DAYS, "teacher origin")
        require({a: labels["arms"][a]["sha"] for a in ARMS} == row["arms"], "teacher arm receipts")
        sources[site] = (row, folder, case, labels)
    return sites, sources


def receipts(root, bridge, source):
    """Bind every run, site and arm receipt and hash every predicted archive once."""
    metrics = bridge / "metrics"
    metric_seal = read_json(metrics / "complete.json")
    record = read_json(metrics / "run.json", metric_seal["run"])
    require(record["protocol"] == PROTOCOL == digest(source / "BRIDGE_PROTOCOL.md"), "protocol")
    require(record["physics"] == PHYSICS and not record["pilot"], "metric identity")
    checked_sources(record["source"], source)
    require(set(record["files"]) == set(TABLES), "metric table schema")
    tables = {}
    for table, proof in record["files"].items():
        path = checked(metrics / (table + ".tsv"), proof["sha"])
        rows = read_rows(path)
        require(len(rows) == proof["count"], f"sealed count: {table}")
        tables[table] = index(rows, TABLES[table])

    identity = None
    groups, audits, raw, seen = {}, [], {}, {}
    for mode, seed in product(MODES, SEEDS):
        folder = bridge / "trace" / mode / str(seed)
        evidence = record["evidence"][mode + str(seed)]
        seal = read_json(folder / "complete.json")
        report = read_json(folder / "run.json", seal["run"])
        require(seal["run"] == evidence["report"], "trace metric binding")
        require(seal["sites"] == 58 and report["sites"] == list(report["receipts"]), "site receipt order")
        require((report["mode"], report["seed"], report["control"]) == (mode, seed, False), "trace settings")
        require(
            report["protocol"] == PROTOCOL and report["physics"] == PHYSICS and report["runtime"] == record["runtime"],
            "trace identity",
        )
        require(
            report["checkpoint"] == evidence["checkpoint"] and report["cpu_s"] == evidence["cpu_s"], "trace provenance"
        )
        checked_sources(report["source"], source)
        checkpoint = report["checkpoint"]
        require(
            checkpoint["report"] == CHECKPOINTS[mode, seed]
            and checkpoint["step"] == 1450
            and checkpoint["network"] == dict(seed=seed, width=24, memory=48),
            "checkpoint identity",
        )
        fit_folder = root / checkpoint["folder"]
        fit = read_json(fit_folder / "run.json", checkpoint["report"])
        ck = fit["checkpoints"]["1450"]
        require(ck["sha"] == checkpoint["weights"] and fit["starting"] == checkpoint["start"], "weight provenance")
        checked(fit_folder / ck["file"], ck["sha"])
        if identity is None:
            identity = report["selection"]
            sites, groups = source_roster(root, identity)
        require(report["selection"] == identity and set(report["sites"]) == set(sites), "training domain")
        expected_years = {s: 24 if mode == "extended" and s in LONG else 6 for s in sites}
        require(fit["contract"]["years"] == expected_years, "training windows")
        successes, failures, neg, controls, elements, byte_count = 0, 0, 0, 0, 0, 0
        max_closure = max_control = 0.0
        for site, sha in report["receipts"].items():
            ticket = read_json(folder / site / "site.json", sha)
            ref, _, _, teacher = groups[site]
            require(
                ticket["site"] == site
                and ticket["case"] == ref["case"]
                and ticket["report"] == ref["report"]
                and ticket["reference"] == ref["arms"]
                and tuple(ticket["arms"]) == ARMS,
                "site binding",
            )
            for arm, row in ticket["arms"].items():
                k = (mode, seed, site, arm)
                seen[k] = row["status"]
                if row["status"] == "ok":
                    require(row["params"] == teacher["arms"][arm]["parameters"], "physical arm parameters")
                    path = checked(folder / site / (arm + ".npz"), row["sha"])
                    byte_count += path.stat().st_size
                    require(row["last_clock"] == 140160 and max(row["closure"].values()) < 1e-8, "physical gate")
                    max_closure = max(max_closure, max(row["closure"].values()))
                    if site == "021.0-111.0":
                        ctrl = row["control"]
                        require(
                            ctrl["pass_all"] and ctrl["max_abs"] <= 1e-8 and ctrl["mismatch"] == 0,
                            "zero-change control",
                        )
                        max_control = max(max_control, ctrl["max_abs"])
                        elements += ctrl["count"]
                        controls += 1
                    if site in SAMPLE:
                        raw[k] = path
                    successes += 1
                    neg += row["negative_days"]
                else:
                    require(
                        row["status"] == "failed" and row["reason"] == tables["failures"][k]["reason"],
                        "attempt failure",
                    )
                    failures += 1
        require(successes + failures == 290 and controls == 5, "trace attempt coverage")
        audits.append(
            dict(
                mode=mode,
                seed=seed,
                sites=58,
                planned=290,
                successes=successes,
                failures=failures,
                negative_days=neg,
                control_arms=controls,
                control_elements=elements,
                control_max_abs=max_control,
                closure_max=max_closure,
                payload_bytes=byte_count,
                report=seal["run"],
                fit=checkpoint["report"],
                weights=checkpoint["weights"],
                cpu_s=report["cpu_s"],
                wall_s=report["wall_s"],
                peak_mib=report["peak_mib"],
            )
        )
    for seed in SEEDS:
        a = record["evidence"]["short" + str(seed)]["checkpoint"]["start"]
        b = record["evidence"]["extended" + str(seed)]["checkpoint"]["start"]
        require(a == b, "matched pretraining start")
    return record, metric_seal, groups, raw, seen, audits, tables


def table_invariants(tables, seen):
    successful = {k for k, value in seen.items() if value == "ok"}
    fail = set(seen) - successful
    change = {k for k in successful if k[-1] != "base" and (*k[:-1], "base") in successful}
    targets = {(*k, "level") for k in successful} | {(*k, "change") for k in change}
    scored = {k[:-1] for k in successful if all((*k[:-1], arm) in successful for arm in ARMS)}
    expected = {
        "targets": targets,
        "supply": successful,
        "failures": fail,
        "response": change,
        "scores": scored,
        "layers": {(*k, i) for k in targets for i in range(1, 12)},
        "periods": {(*k, group, name) for k in successful for group, names in PERIODS.items() for name in names},
    }
    for table, keys in expected.items():
        require(set(tables[table]) == keys, f"unmatched keys: {table}")
        require(all(row["cohort"] == cohort(row["site"]) for row in tables[table].values()), "cohort labels")
    for k, target in tables["targets"].items():
        rows = [tables["layers"][(*k, i)] for i in range(1, 12)]
        for variable in ("shumdiag", "stempdiag", "roots"):
            for suffix in ("bias", "mae", "rmse"):
                field = variable + "_" + suffix
                values = [r[field] for r in rows]
                actual = math.sqrt(mean(v * v for v in values)) if suffix == "rmse" else mean(values)
                close(actual, target[field], (k, field))
        close(target["roots_bias"], 0, "root weight sum")
        require(all(row["switch_rate"] is None for row in rows) == (k[-1] == "change"), "switch denominator")
        if k[-1] == "level":
            s = tables["supply"][k[:-1]]
            close(mean(r["switch_rate"] for r in rows), s["profile_switch_rate"], "profile layer gate")
            close(5.5 * target["roots_mae"], s["root_tv"], "root total variation")
    for k, s in tables["supply"].items():
        target = tables["targets"][(*k, "level")]
        require(s["day_count"] == DAYS and 0 < s["light_steps"] <= STEPS, "day/count")
        close(s["light_switch_count"] / s["light_steps"], s["light_switch_rate"], "supply gate")
        close(s["predicted_gpp"] - s["physical_gpp"], target["GPP_bias"], "daily GPP bias")
        sums = {}
        for partition, names in PERIODS.items():
            rows = [tables["periods"][(*k, partition, name)] for name in names]
            require(
                sum(r["steps"] for r in rows) == (STEPS if partition == "supply" else s["light_steps"]), "stratum count"
            )
            for row in rows:
                require(
                    all((row[m] is None) == (row["steps"] == 0) for m in ("h_bias", "h_mae", "q_bias", "q_mae")),
                    "undefined bin",
                )
            sums[partition] = sum(r["abs_steps_per_day"] for r in rows)
            close(sum(r["GPP_bias_per_day"] for r in rows), target["GPP_bias"], "half-hour GPP bias")
            close(sum(r["physical_gpp_per_day"] for r in rows), s["physical_gpp"], "half-hour physical GPP")
            shares = [r["error_share"] for r in rows]
            require(all(x is None for x in shares) == (sums[partition] == 0), "GPP share denominator")
            if sums[partition] != 0:
                close(sum(shares), 1, "GPP shares")
        close(sums["supply"], sums["clock"], "dark GPP sum")
        close(sums["supply"], sums["joint"], "joint GPP sum")
        both = tables["periods"][(*k, "joint", "both_wet")]
        require(s["both_wet_steps"] == both["steps"], "common wet steps")
        close(s["both_wet_h_mae"], both["h_mae"], "common wet magnitude")
        close(s["both_wet_share"], both["error_share"], "common wet error share")
        wet_switch = [tables["periods"][(*k, "joint", name)] for name in ("only_teacher", "only_hybrid")]
        require(sum(r["steps"] for r in wet_switch) == s["light_switch_count"], "supply mismatch")
    for k, row in tables["response"].items():
        delta = tables["targets"][(*k, "change")]
        for name in RESPONSE_VARS:
            close(row[name + "_predicted"] - row[name + "_physical"], row[name + "_error"], "paired response")
            for suffix in ("physical", "predicted", "error"):
                v = row[name + "_" + suffix]
                mag = row[name + "_" + suffix + "_abs"]
                require(mag + 1e-12 >= abs(v), "absolute response")
            if name in ("GPP", "Ra"):
                close(row[name + "_error"], delta[name + "_bias"], "daily response bias")
                close(row[name + "_error_abs"], delta[name + "_mae"], "daily response magnitude")


def raw_score(truth, prediction):
    import numpy as np

    # Independently implement the 72 month means and six end stocks, using
    # direct slices so this check does not reuse shared_score.periods.
    lengths = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

    def fold(x):
        monthly = []
        start = 0
        for n in lengths * 6:
            monthly.append(x[start : start + n].mean(0))
            start += n
        monthly = np.asarray(monthly)
        return [x[364::365, j] if j in (2, 3) else monthly[:, j] for j in range(6)]

    ref = {arm: fold(z) for arm, z in truth.items()}
    pred = {arm: fold(z) for arm, z in prediction.items()}
    errs = {arm: [p - t for p, t in zip(pred[arm], ref[arm], strict=True)] for arm in ARMS}
    scale = np.maximum([np.sqrt(np.square(v).mean()) for v in ref["base"]], (0.25, 0.20, 1, 1, 0.10, 0.05))
    a = [np.sqrt(np.square(e).mean()) / scale[j] for arm in ARMS for j, e in enumerate(errs[arm])]
    d = [np.sqrt(np.square(e - errs["base"][j]).mean()) / scale[j] for arm in ARMS[1:] for j, e in enumerate(errs[arm])]
    return mean(a), mean(d)


def raw_sample(groups, raw, tables):
    import numpy as np

    def subset(path, keys):
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in keys}

    state_keys = ("humrel", "qsurf", "growth", "roots", "gpp", "active", "clock", "obs")
    expected_clock = 35040 + 48 * np.arange(1, DAYS + 1)
    checks = 0
    for site in SAMPLE:
        row, folder, case, labels = groups[site]
        initial = subset(
            checked(folder / "cases" / site / "initial.npz", case["initial"]),
            ("column.fast.humrel", "column.fast.qsurf", "column.clock"),
        )
        weather = folder / "cases" / site / "weather"
        met = read_json(weather / "run.json", case["weather"])
        forcing = subset(checked(weather / "atmosphere.npz", met["forcing"]), ("swdown", "istp"))
        np.testing.assert_array_equal(forcing["istp"][:, -1], expected_clock)
        require(initial["column.clock"] == 35040, "raw initial clock")
        lit = forcing["swdown"] > GATE
        ref_obs, predictions = {}, defaultdict(dict)
        for arm in ARMS:
            path = checked(folder / "labels" / site / (arm + ".npz"), row["arms"][arm])
            truth = subset(path, state_keys + ("next_humrel", "next_qsurf"))
            np.testing.assert_array_equal(truth["clock"], expected_clock)
            for name in ("humrel", "qsurf"):
                np.testing.assert_array_equal(truth[name][1:, 0], truth["next_" + name][:-1])
                close(float(truth[name][0, 0]), float(initial["column.fast." + name]), "teacher initial inlet")
            ref_obs[arm] = truth["obs"]
            for mode, seed in product(MODES, SEEDS):
                k = (mode, seed, site, arm)
                y = subset(
                    raw[k], state_keys + ("profile_switch", "shumdiag", "stempdiag", "column.roots", "column.clock")
                )
                np.testing.assert_array_equal(y["clock"], expected_clock)
                require(y["column.clock"] == expected_clock[-1], "sample terminal clock")
                np.testing.assert_array_equal(y["roots"][-1], y.pop("column.roots"))
                for name in ("humrel", "qsurf"):
                    close(float(y[name][0, 0]), float(initial["column.fast." + name]), "prediction initial inlet")
                np.testing.assert_allclose(y["gpp"].sum(1), y["obs"][:, 0], rtol=1e-13, atol=1e-12)
                np.testing.assert_array_equal(y["gpp"][~y["active"]], 0)
                require(
                    np.max(abs(y["obs"][:, 0] - y["obs"][:, 1] - y["obs"][:, 4:].sum(1))) < 1e-8,
                    "sample carbon balance",
                )
                err = {name: y[name] - truth[name] for name in ("humrel", "qsurf", "growth", "roots", "gpp")}
                err["qsurf"] *= 1000
                err.update(
                    {
                        name: y["obs"][:, j] - truth["obs"][:, j]
                        for j, name in enumerate(("GPP", "NPP", "AGB", "BGB", "Rm", "Rg"))
                    }
                )
                err["Ra"] = err["Rm"] + err["Rg"]
                target = tables["targets"][(*k, "level")]
                for name, diff in err.items():
                    if name == "gpp":
                        continue
                    for suffix, value in (
                        ("bias", diff.mean()),
                        ("mae", abs(diff).mean()),
                        ("rmse", np.sqrt(np.square(diff).mean())),
                    ):
                        close(float(value), target[name + "_" + suffix], (k, name, suffix))
                for name in ("shumdiag", "stempdiag"):
                    totals = y[name].sum(axis=(0, 1)) / (STEPS * 11)
                    for j, suffix in enumerate(("bias", "mae", "rmse")):
                        close(
                            float(np.sqrt(totals[j]) if j == 2 else totals[j]),
                            target[name + "_" + suffix],
                            (k, name, suffix),
                        )
                truth_wet = truth["humrel"] > GATE
                y_wet = y["humrel"] > GATE
                both = lit & truth_wet & y_wet
                switched = lit & (truth_wet != y_wet)
                root_diff = np.any((truth["roots"] > 0) != (y["roots"] > 0), axis=1)
                positive = (truth["obs"][:, 0] > 0) & (y["obs"][:, 0] > 0)
                gpp_abs = np.abs(err["gpp"])
                daily_abs = np.abs(err["GPP"])

                def share(a, mask):
                    return float(a[mask].sum() / a.sum()) if a.sum() else None

                expected = dict(
                    light_steps=int(lit.sum()),
                    both_wet_steps=int(both.sum()),
                    light_switch_count=int(switched.sum()),
                    light_switch_rate=float(switched.sum() / lit.sum()),
                    both_wet_h_mae=float(abs(err["humrel"][both]).mean()) if both.any() else None,
                    both_wet_h_bias=float(err["humrel"][both].mean()) if both.any() else None,
                    both_wet_share=share(gpp_abs, both),
                    switch_share=share(gpp_abs, switched),
                    root_support_miss=float(root_diff.mean()),
                    root_support_GPP_share=share(daily_abs, root_diff),
                    root_tv=float(abs(err["roots"]).sum(1).mean() / 2),
                    both_photo_days=int(positive.sum()),
                    both_photo_day_share=share(daily_abs, positive),
                )
                for name, value in expected.items():
                    close(value, tables["supply"][k][name], (k, name))
                h = truth["humrel"]
                bins = (
                    lit & (h <= GATE),
                    lit & (h > GATE) & (h < 0.3),
                    lit & (h >= 0.3) & (h < 0.95),
                    lit & (h >= 0.95),
                )
                for name, mask in zip(PERIODS["supply"][1:], bins, strict=True):
                    q = tables["periods"][(*k, "supply", name)]
                    close(int(mask.sum()), q["steps"], "raw stress bins")
                    close(share(gpp_abs, mask), q["error_share"], "raw stress GPP shares")
                predictions[mode, seed][arm] = y["obs"]
                checks += 1
        for (mode, seed), values in predictions.items():
            a, d = raw_score(ref_obs, values)
            row = tables["scores"][mode, seed, site]
            close(a, row["A"], "sample A")
            close(d, row["D"], "sample D")
    return checks


def station_values(rows, field):
    """First average arms within each seed, then seeds within station."""
    by_seed = defaultdict(list)
    for row in rows:
        if row[field] is not None:
            by_seed[row["site"], row["seed"]].append(row[field])
    by_site = defaultdict(list)
    for (site, _), values in by_seed.items():
        by_site[site].append(mean(values))
    return {site: mean(values) for site, values in by_site.items()}, sum(map(len, by_seed.values()))


def metric_stats(rows, field):
    values, defined = station_values(rows, field)
    return (mean(values.values()) if values else None, len(values), defined)


def groups(rows, dimensions, *, aggregate_arm=True, response=False):
    """Build equal-arm/seed/site groups; no absent measurement is replaced by zero."""
    buckets = defaultdict(list)
    for row in rows:
        arm = row.get("arm")
        possible_arms = (arm, "all") if arm is not None and aggregate_arm else (arm,)
        if row.get("kind") == "change" or response:
            possible_arms = tuple("all_changes" if x == "all" else x for x in possible_arms)
        for station_group, seed, a in product(("all58", row["cohort"]), ("both", str(row["seed"])), possible_arms):
            k = (row.get("mode"), station_group, seed, a, *key(row, dimensions))
            buckets[k].append(row)
    return buckets


def common_headers(k, rows, dimensions):
    result = dict(mode=k[0], cohort=k[1], seed=k[2])
    if k[3] is not None:
        result["arm"] = k[3]
    result.update(zip(dimensions, k[4:], strict=True))
    return dict(**result, sites=len({r["site"] for r in rows}), rows=len(rows))


def aggregate(rows, dimensions=(), *, fields=None, counts=(), response=False):
    """Summarize bridge_read-style metric records. Optional counts retain pooled denominators."""
    rows = list(rows)
    require(rows, "empty aggregation")
    if fields is None:
        fields = [k for k in rows[0] if k not in IDENTIFIERS | {"seed", "layer"}]
    result = []
    for k, records in groups(rows, dimensions, response=response).items():
        row = common_headers(k, records, dimensions)
        for name in fields:
            value, n, nr = metric_stats(records, name)
            row.update({name: value, name + "_sites": n, name + "_rows": nr})
        for f in counts:
            row[f + "_pooled"] = sum(r[f] for r in records)
        result.append(row)
    return result


def direction(a, b):
    return (a > 0) - (a < 0), (b > 0) - (b < 0)


def response_summary(rows):
    result = []
    for k, records in groups(rows, (), response=True).items():
        row = common_headers(k, records, ())
        for name in RESPONSE_VARS:
            r = dict(**row, variable=name)
            for suffix in ("physical", "predicted", "error", "physical_abs", "predicted_abs", "error_abs"):
                r[suffix] = metric_stats(records, name + "_" + suffix)[0]
            signs = [direction(x[name + "_physical"], x[name + "_predicted"]) for x in records]
            r.update(
                physical_pos=sum(a > 0 for a, b in signs),
                physical_neg=sum(a < 0 for a, b in signs),
                physical_zero=sum(a == 0 for a, b in signs),
                predicted_pos=sum(b > 0 for a, b in signs),
                predicted_neg=sum(b < 0 for a, b in signs),
                predicted_zero=sum(b == 0 for a, b in signs),
                sign_equal_nonzero=sum(a == b != 0 for a, b in signs),
                sign_opposite=sum(a * b == -1 for a, b in signs),
                one_zero=sum((a == 0) != (b == 0) for a, b in signs),
                both_zero=sum(a == b == 0 for a, b in signs),
            )
            result.append(r)
    return result


def paired(rows, name, fields):
    """Count seed-specific improvement and agreement between seeds on matched sites/arms."""
    rows = list(rows)
    identifiers = ("seed", "site") + tuple(k for k in ("arm", "kind") if k in rows[0])
    short = index([r for r in rows if r["mode"] == "short"], identifiers)
    extended = index([r for r in rows if r["mode"] == "extended"], identifiers)
    result = []
    for field in fields:
        comparisons = []
        for k in sorted(short.keys() & extended.keys()):
            a, b = short[k], extended[k]
            if a[field] is None or b[field] is None:
                continue
            comparisons.append(
                dict(
                    **{q: v for q, v in a.items() if q in IDENTIFIERS | {"seed"}},
                    short=a[field],
                    extended=b[field],
                    delta=b[field] - a[field],
                )
            )
        dimensions = ("kind",) if "kind" in rows[0] else ()
        for k, records in groups(comparisons, dimensions, response=name == "response").items():
            row = common_headers(k, records, dimensions)
            del row["mode"]
            row.update(table=name, metric=field)
            for f in ("short", "extended", "delta"):
                row[f] = metric_stats(records, f)[0]
            by_station, _ = station_values(records, "delta")
            row.update(
                stations_lower=sum(v < 0 for v in by_station.values()),
                stations_higher=sum(v > 0 for v in by_station.values()),
                stations_equal=sum(v == 0 for v in by_station.values()),
                rows_lower=sum(r["delta"] < 0 for r in records),
                rows_higher=sum(r["delta"] > 0 for r in records),
            )
            seed_values = {s: station_values([r for r in records if r["seed"] == s], "delta")[0] for s in SEEDS}
            common = seed_values[43].keys() & seed_values[71].keys()
            row.update(
                paired_seed_sites=len(common),
                both_lower=sum(seed_values[43][s] < 0 and seed_values[71][s] < 0 for s in common),
                both_higher=sum(seed_values[43][s] > 0 and seed_values[71][s] > 0 for s in common),
                opposite_seed_sign=sum(seed_values[43][s] * seed_values[71][s] < 0 for s in common),
            )
            result.append(row)
    return result


def crosscheck_swap(tables, path):
    with path.open(encoding="utf8", newline="") as stream:
        rows = {(r["group"], r["metric"]): r for r in csv.DictReader(stream, delimiter="\t")}
    scores = [r for r in tables["scores"].values() if r["mode"] == "extended" and r["site"] in LONG]
    max_diff = 0.0
    mappings = {f"{r['seed']}/{r['site']}": [r] for r in scores}
    mappings.update({s: [r for r in scores if r["site"] == s] for s in LONG})
    mappings.update({f"seed{s}": [r for r in scores if r["seed"] == s] for s in SEEDS})
    mappings["paired"] = scores
    for group, entries in mappings.items():
        for m in ("A", "D"):
            expected = float(rows[group, m]["E0"])
            actual = mean(r[m] for r in entries)
            close(expected, actual, (group, m, "B4 no replacement"))
            max_diff = max(max_diff, abs(expected - actual))
    return dict(cases=len(mappings), comparisons=2 * len(mappings), max_abs=max_diff, sha=digest(path))


def save(path, rows):
    require(rows, f"empty summary {path}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (format(v, ".12g") if isinstance(v, float) else v) for k, v in row.items()})
    return dict(count=len(rows), sha=digest(path))


def run(root, output, cpu):
    import numpy as np
    import psutil

    import jax_orchidee

    start, wall = process_time(), perf_counter()
    process = psutil.Process()
    require(process.cpu_affinity() == [cpu], "CPU affinity")
    bridge = root / "outputs/research/monthly_coarse_graining/bridge_644ca7bf"
    source = Path(__file__).parent
    record, seal, sources, raw, seen, audits, tables = receipts(root, bridge, source)
    table_invariants(tables, seen)
    checks = raw_sample(sources, raw, tables)
    cross = crosscheck_swap(tables, source / "BRIDGE_SWAP_EFFECTS.tsv")
    require(len(seen) == 1160 and checks == 40, "registered complete raw sample")
    output.mkdir(parents=True, exist_ok=False)
    values = {k: list(v.values()) for k, v in tables.items()}
    paired_rows = []
    for table, fields in {
        "scores": ("A", "D"),
        "targets": (
            "shumdiag_mae",
            "stempdiag_mae",
            "qsurf_mae",
            "humrel_mae",
            "growth_mae",
            "roots_mae",
            "GPP_mae",
            "Ra_mae",
            "AGB_mae",
            "BGB_mae",
        ),
        "supply": ("light_switch_rate", "active_error_rate", "both_wet_h_mae", "root_support_miss", "root_tv"),
        "response": tuple(k + "_error_abs" for k in RESPONSE_VARS),
    }.items():
        paired_rows.extend(paired(values[table], table, fields))
    reports = {
        "AUDIT": audits,
        "SCORES": aggregate(values["scores"]),
        "TARGETS": aggregate(values["targets"], ("kind",)),
        "LAYERS": aggregate(values["layers"], ("kind", "layer")),
        "SUPPLY": aggregate(
            values["supply"],
            counts=(
                "day_count",
                "light_steps",
                "both_wet_steps",
                "light_switch_count",
                "both_photo_steps",
                "both_photo_days",
            ),
        ),
        "PERIODS": aggregate(values["periods"], ("kind", "group"), counts=("steps",)),
        "RESPONSE": response_summary(values["response"]),
        "PAIRED": paired_rows,
    }
    files = {k: save(output / ("BRIDGE_TRACE_" + k + ".tsv"), rows) for k, rows in reports.items()}
    receipt = dict(
        metric_receipt=seal["run"],
        metric_files=record["files"],
        source=digest(Path(__file__)),
        trace_receipts=[{k: row[k] for k in ("mode", "seed", "report")} for row in audits],
        checks=checks,
        swap=cross,
        files=files,
        cpu=cpu,
        python=sys.executable,
        module=jax_orchidee.__file__,
        numpy=np.__version__,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
        peak_mib=process.memory_info().peak_wset / 2**20,
    )
    (output / "audit.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    run(args.root, args.output, args.cpu)
