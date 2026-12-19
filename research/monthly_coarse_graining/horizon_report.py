"""Validate and tabulate matched horizon experiments under prescribed exchange.

Moisture, supply and evaporation-limit errors are dimensionless. Water gaps,
balance, unmet demand and potential-limit exposure are mm; exposure is a
proxy, not actual evaporation. Root mismatch is in days; gate and failure
counts are in half-hour steps. Pair differences are B minus A and C minus B:
negative values mean improvement for error and mismatch metrics, but signed
water gaps have no universal better direction. CPU and wall costs are seconds.
"""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

ARMS = ("feedback", "direct")
SEEDS = (17, 41, 83)
GROUPS = "ABC"
PERIODS = {"109": {"full": 101, "early": 7, "dry": 77, "rewet": 17, "fit": 84}, "359": {"full": 7}}
REPORTED = (("109", "fit"), ("109", "rewet"), ("109", "full"), ("359", "full"))
METRICS = (
    "mc_rmse",
    "h_mae",
    "root_days",
    "first_root_day",
    "longest_root_run_days",
    "light_gate_steps",
    "missed_light_supply_steps",
    "false_light_supply_steps",
    "light_steps",
    "limit_mae",
    "entry_limit_mae",
    "potential_limit_exposure_mm",
    "max_balance_mm",
    "infeasible_steps",
    "under_steps",
    "under_errors",
    "end_storage_gap_mm",
    "unmet_demand_mm",
    "signed_take_gap_mm",
    "signed_runoff_gap_mm",
    "signed_drain_gap_mm",
)
PAIRED = tuple(k for k in METRICS if k not in ("first_root_day", "light_steps"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _manifest(path):
    raw = path.read_bytes()
    data = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"nonfinite JSON {x}")))
    return data, hashlib.sha256(raw).hexdigest()


def _keys(arm, seed):
    prefix = f"{arm}_{seed}"
    yield prefix + "_start", "start", "shared"
    for stage in ("budget", "final"):
        for group in GROUPS:
            yield prefix + "_" + group + ("_budget" if stage == "budget" else ""), stage, group


def _trial_check(folder, info, name, trial):
    path = folder / f"{name}_trace.npy"
    require(digest(path) == trial["trace"], f"trace fingerprint: {name}")
    data = np.load(path, allow_pickle=False)
    require(data.shape == (trial["updates"], len(info["columns"])) and len(data) > 0, f"trace shape: {name}")
    cpu = data[:, info["columns"].index("cpu_s")]
    wall = data[:, info["columns"].index("wall_s")]
    require(
        np.isfinite(cpu).all() and np.isfinite(wall).all() and np.all(np.diff(cpu) >= 0) and np.all(np.diff(wall) >= 0),
        f"trace clock: {name}",
    )
    require(cpu[-1] == trial["cpu_s"] and wall[-1] == trial["wall_s"], f"trace totals: {name}")
    if not trial["failed_at"]:
        require(trial["updates"] == info["updates"] and np.isfinite(data).all(), f"training incomplete: {name}")
        require(
            np.array_equal(data[0, :7], trial["first"]) and np.array_equal(data[-1, :7], trial["last"]),
            f"trace endpoints: {name}",
        )
    else:
        require(trial["failed_at"] == len(data), f"failure index: {name}")
    if "budget" in trial:
        i = trial["budget_updates"]
        require(
            0 < i < len(cpu)
            and cpu[i - 1] <= info["budget_cpu_s"] < cpu[i]
            and cpu[i - 1] == trial["budget_cpu_s"]
            and cpu[i] == trial["next_cpu_s"],
            f"budget cutoff: {name}",
        )


def _periods(row, key, score_dir):
    for site, expected in PERIODS.items():
        item = row[site]
        require(digest(score_dir / f"{key}_{site}.npz") == item["trajectory"], f"trajectory fingerprint: {key} {site}")
        periods = item["periods"]
        require(set(periods) == set(expected), f"periods: {key} {site}")
        for period, days in expected.items():
            data = periods[period]
            require(data["days"] == days and all(k in data for k in METRICS), f"period fields: {key} {site} {period}")
            for field in METRICS:
                value = data[field]
                require(
                    (field == "first_root_day" and value is None)
                    or (isinstance(value, (float, int)) and not isinstance(value, bool) and np.isfinite(value)),
                    f"invalid metric: {key} {site} {period} {field}",
                )


def build(matched):
    """Return validated trial rows, paired rows and JSON summary; no outputs written."""
    matched = Path(matched)
    score, score_hash = _manifest(matched / "score" / "run.json")
    fits = {arm: _manifest(matched / arm / "run.json") for arm in ARMS}
    require(set(score["fits"]) == set(ARMS), "score fit arms")
    common = (
        "physics",
        "inputs",
        "seeds",
        "fit_days",
        "block_days",
        "columns",
        "rate",
        "daily",
        "daily_rate",
        "remat",
        "updates",
        "budget_cpu_s",
        "masks",
    )
    first = fits[ARMS[0]][0]
    require(
        first["seeds"] == list(SEEDS) and first["fit_days"] == [84, 7] and first["block_days"] == 7,
        "expected seed and fit schedule",
    )
    require(
        first["columns"]
        == ["loss", "grad_norm", "flux", "cumulative", "state", "balance_mm", "infeasible", "wall_s", "cpu_s"],
        "trace columns",
    )
    expected_keys = {k for arm in ARMS for seed in SEEDS for k, _, _ in _keys(arm, seed)}
    require(set(score["scores"]) <= expected_keys, "unexpected scored checkpoint")
    rows = []
    for arm in ARMS:
        info, fit_hash = fits[arm]
        require(info["arm"] == arm and score["fits"][arm] == fit_hash, f"fit fingerprint: {arm}")
        require(all(info[k] == first[k] for k in common), f"paired schedule or inputs: {arm}")
        require(info["physics"] == score["physics"] and info["inputs"] == score["inputs"], f"score inputs: {arm}")
        require(all(score["scripts"].get(k) == v for k, v in info["scripts"].items()), f"script fingerprints: {arm}")
        require(set(info["starts"]) == {f"{arm}_{seed}" for seed in SEEDS}, f"starts: {arm}")
        require(set(info["trials"]) == {f"{arm}_{seed}_{g}" for seed in SEEDS for g in GROUPS}, f"trials: {arm}")
        for seed in SEEDS:
            start_name = f"{arm}_{seed}"
            start = info["starts"][start_name]
            offset = SEEDS.index(seed)
            require(start["order"] == GROUPS[offset:] + GROUPS[:offset], f"order: {start_name}")
            require(
                start["schedule"] == first["starts"][f"{ARMS[0]}_{seed}"]["schedule"],
                f"pretraining schedule: {start_name}",
            )
            for group in GROUPS:
                name = f"{start_name}_{group}"
                trial = info["trials"][name]
                require(trial["seed"] == seed and trial["group"] == group, f"trial identity: {name}")
                _trial_check(matched / arm, info, name, trial)
                if trial["failed_at"]:
                    require(
                        score["failures"].get(name, {}).get("train") == trial["failed_at"],
                        f"unrecorded training failure: {name}",
                    )
            for key, stage, group in _keys(arm, seed):
                trial = info["trials"].get(f"{start_name}_{group}", {})
                expected = start["checkpoint"] if stage == "start" else trial.get(stage)
                recorded = score["scores"].get(key)
                row = dict(
                    key=key,
                    arm=arm,
                    seed=seed,
                    group=group,
                    stage=stage,
                    status="missing" if recorded is None else "scored",
                    train_failed_at=trial.get("failed_at"),
                    updates=trial.get("updates"),
                    budget_updates=trial.get("budget_updates"),
                    cpu_s=trial.get("cpu_s"),
                    cpu_s_per_update=(trial["cpu_s"] / trial["updates"] if trial else None),
                    median_wall_s_per_update=trial.get("median_s"),
                    checkpoint=expected,
                )
                if recorded is not None:
                    require(
                        expected is not None
                        and all(
                            recorded[k] == v
                            for k, v in dict(arm=arm, seed=seed, group=group, stage=stage, checkpoint=expected).items()
                        ),
                        f"score identity: {key}",
                    )
                    require(digest(matched / arm / f"{key}.npz") == expected, f"checkpoint fingerprint: {key}")
                    _periods(recorded, key, matched / "score")
                    for site in PERIODS:
                        full = recorded[site]["periods"]["full"]
                        failed = bool(full["infeasible_steps"] or full["max_balance_mm"] >= 1e-8)
                        failure = score["failures"].get(key + "_" + site)
                        require((failure is not None) == failed, f"forward failure record: {key} {site}")
                        if failed:
                            require(failure.get("forward") == full, f"forward failure details: {key} {site}")
                    for site, period in REPORTED:
                        for metric in METRICS:
                            row[f"{site}_{period}_{metric}"] = recorded[site]["periods"][period][metric]
                    if any(key + "_" + site in score["failures"] for site in PERIODS):
                        row["status"] = "forward_failure"
                rows.append(row)
    # Training failures and absent budget/final checkpoints remain explicit rows.
    index = {(r["arm"], r["seed"], r["stage"], r["group"]): r for r in rows}
    pair_rows = []
    for arm in ARMS:
        for stage in ("budget", "final"):
            for left, right in (("A", "B"), ("B", "C")):
                by_seed = []
                for seed in SEEDS:
                    a, b = index[arm, seed, stage, left], index[arm, seed, stage, right]
                    pair = dict(
                        arm=arm,
                        stage=stage,
                        comparison=f"{right}-{left}",
                        seed=seed,
                        left_status=a["status"],
                        right_status=b["status"],
                    )
                    for site, period in REPORTED:
                        for metric in PAIRED:
                            field = f"{site}_{period}_{metric}"
                            x, y = a.get(field), b.get(field)
                            pair[field] = y - x if x is not None and y is not None else None
                    by_seed.append(pair)
                    pair_rows.append(pair)
                median = dict(
                    arm=arm,
                    stage=stage,
                    comparison=f"{right}-{left}",
                    seed="median",
                    left_status="includes all seeds",
                    right_status="includes all seeds",
                )
                for site, period in REPORTED:
                    for metric in PAIRED:
                        field = f"{site}_{period}_{metric}"
                        values = [r[field] for r in by_seed]
                        median[field] = statistics.median(values) if all(v is not None for v in values) else None
                pair_rows.append(median)
    counts = {
        arm: {
            "planned": sum(r["arm"] == arm for r in rows),
            "scored": sum(r["arm"] == arm and r["status"] != "missing" for r in rows),
            "missing": sum(r["arm"] == arm and r["status"] == "missing" for r in rows),
            "forward_failures": sum(r["arm"] == arm and r["status"] == "forward_failure" for r in rows),
            "training_failures": sum(bool(t["failed_at"]) for t in fits[arm][0]["trials"].values()),
            "budget_checkpoints": sum("budget" in t for t in fits[arm][0]["trials"].values()),
            "final_checkpoints": sum("final" in t for t in fits[arm][0]["trials"].values()),
        }
        for arm in ARMS
    }
    summary = dict(
        script_sha256=digest(Path(__file__)),
        score_sha256=score_hash,
        fit_sha256={a: fits[a][1] for a in ARMS},
        physics=first["physics"],
        inputs=first["inputs"],
        schedule={k: first[k] for k in common if k not in ("physics", "inputs")},
        counts=counts,
        recorded_failures=score["failures"],
        paired_difference="right minus left; negative is better only for nonnegative errors/counts",
        missing_policy="missing rows retained; median only with all three seed pairs",
    )
    return rows, pair_rows, summary


def _csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, pairs, summary = build(args.matched)
    args.output.mkdir(parents=True, exist_ok=False)
    _csv(args.output / "trials.csv", rows)
    _csv(args.output / "pairs.csv", pairs)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
