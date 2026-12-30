"""Device-free readback of actual single-model D15 timings, discrete decisions and VJPs."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from . import d15_archive as proof
from . import d15_plan as plan
from . import replicate_tables, sapling_compare, teacher50_store
from .delivery_capture import verify
from .succession_receive import write_once


def load(path):
    item, pin = teacher50_store.sealed(path)
    cfg = item["config"]
    k = cfg["phase"] + "1"
    spec, order = plan.schedule(k)
    n = cfg["width"]
    expected = order[-1] if n == 3 else sum(order, [])[:n]
    verify(
        item["base"] == proof.BASE
        and item["proof"] == proof.PROOF
        and cfg["key"] == path.name
        and item["seed"] == plan.INIT
        and item["stations"] == expected
        and set(item["pins"]) == set(expected)
        and item["lr"] == spec.rate
        and item["interval"] == spec.step_years
        and item["detach"] == spec.detach_days
        and len(item["replays"]) == 3
        and (not (path / "failure.json").exists()),
        "wrong experiment",
    )
    if cfg["mode"] == "prefix":
        verify(item["root_check"]["pass_1e8"], "root fixture")
    for i, replay in enumerate(item["replays"]):
        verify(
            replay["replay"] == i
            and replay["accepted"]
            and replay["count"] == 1
            and replay["grad_norm"] > 0
            and replay["update_norm"] > 0
            and replay["issues"] == [None] * 5
            and replay["elapsed_s"] > 0
            and replay["clocks"] == ([] if k == "P1" else [17520 * (j + 1) for j in range(5)])
            and (not i or replay["repeatability"]["pass_1e8"]),
            "step evidence",
        )
    with np.load(plan.data.checked(path / "vectors.npz", item["digest"]), allow_pickle=False) as z:
        data = dict(z)
    verify(
        sum(a.size for name, a in data.items() if name.startswith("weights_")) == 80616
        and sum(a.size for name, a in data.items() if name.startswith("grad_")) == 80616
        and int(data["adam_0"]) == 1
        and data["support_0"].shape == (n, 11)
        and all(np.isfinite(x).all() for x in data.values()),
        "weight or gradient schema",
    )
    item["receipt"] = pin
    return item, data


def timing(x):
    b = x["build"]
    trials = x["replays"]
    s = x["config"]
    years = x["interval"]
    hot = median(v["elapsed_s"] for v in trials[1:])
    return dict(
        probe=s["key"],
        phase=s["phase"],
        width=s["width"],
        models=1,
        origin=s["origin"],
        implementation=s["mode"],
        device=x["runtime"]["device"],
        jax=x["runtime"]["versions"][0],
        years=years,
        AD_days=x["detach"],
        opportunities=1,
        checked_replays=len(trials) - 1,
        setup_s=x["before_read_s"],
        read_s=x["read_s"],
        pack_s=x["input"]["pack_s"],
        transfer_s=x["input"]["transfer_s"],
        lower_s=sum(v["lower_s"] for v in b.values()),
        compile_s=sum(v["compile_s"] for v in b.values()),
        cold_wall_s=x["first_wall_s"],
        hot_1_s=trials[1]["elapsed_s"],
        hot_2_s=trials[2]["elapsed_s"],
        hot_s=hot,
        hot_station_years_s=s["width"] * years / hot,
        hot_adam_s=median(v["adam_s"] for v in trials[1:]),
        peak_mib=x["memory"]["peak_mib"],
        device_peak_bytes=x["memory"]["device"].get("peak_bytes_in_use", ""),
        receipt=x["receipt"],
    )


def paired(a, b):
    left, x = a
    right, y = b
    for key in (
        "input_pin",
        "stations",
        "weights",
        "initial",
        "pins",
        "norm",
        "lr",
        "detach",
        "seed",
        "interval",
        "dataset",
        "parent",
    ):
        verify(left[key] == right[key], "changed input: " + key)
    compare = sapling_compare.diff(x, y)
    verify(
        set(compare) == {"weights", "grad", "adam", "carry", "discrete", "support", "loss"}, "not all fields compared"
    )
    ok = all(v["integers"] and v["max_abs"] <= 1e-8 for v in compare.values())
    return dict(
        control=left["config"]["key"],
        test=right["config"]["key"],
        passed=ok,
        speed=timing(left)["hot_s"] / timing(right)["hot_s"],
        **{"max_" + k: s["max_abs"] for k, s in compare.items()},
        **{"exact_" + k: s["integers"] for k, s in compare.items()},
        grad_rel_l2=compare["grad"]["rel_l2"],
    )


def official(item, data, review):
    """This comparison is limited to observables emitted in the formal 0.10.1 pathway."""
    cfg = item["config"]
    key = cfg["phase"] + "1"
    pilot = cfg["origin"] == "pilot"
    base = review / "preflight" / key if pilot else review / key
    if cfg["width"] != 8 or not (base / "fit/release/run.json").exists():
        return None
    first = base / "fit/batch-001.json"
    if pilot and not first.is_file():
        # Early readback recovered the last receipt only. Verify the extra
        # first receipt against its signed successor in the two-batch trial.
        first = review / proof.TRIAL / key / "fit/batch-001.json"
        plan.data.checked(first, plan.jread(base / "fit/batch-002.json")["previous"])
    batch = plan.jread(first)
    rec = plan.jread(base / "fit/release/run.json")
    verify(
        batch["inputs"] == item["pins"]
        and batch["sites"] == item["stations"]
        and rec["config"]["weights"] == item["weights"]
        and rec["config"]["pilot"] == pilot
        and rec["config"]["identity"]["environment"]["jax"] == "0.10.1",
        "benchmark vs training",
    )
    event = batch["detail"]["intervals"][0]
    sample = item["replays"][0]
    verify(event["updated"] == [True] and event["learning_rate"] == item["lr"] and event["count"] == [1], "first event")
    d = {
        "gradient_norm": abs(sample["grad_norm"] - event["grad_norm"][0][0]),
        "update_norm": abs(sample["update_norm"] - event["step_norm"][0][0]),
    }
    segments = batch["detail"]["segments"][:5]
    for i, seg in enumerate(segments):
        d["loss_" + str(i)] = float(np.max(abs(data[f"loss_{3 * i}"] - seg["loss"][0])))
        if key == "A1":
            stats = data[f"loss_{3 * i + 2}"]
            d["stock_" + str(i)] = float(np.max(abs(stats[:, 2:4].reshape(-1) - seg["stock"][0])))
            d["balance_" + str(i)] = float(np.max(abs(stats[:, 7] - seg["balance"][0])))
    return dict(
        key=key,
        probe=cfg["key"],
        origin=cfg["origin"],
        formal_path_s=sum(v["compute_s"] for v in segments) + event["adam_s"],
        input_read_s=batch["read_s"],
        observed_max_delta=max(d.values()),
        passed=max(d.values()) <= 1e-8,
        **d,
    )


def summarize(home, dest):
    rows = {}
    for path in sorted((home / "device").glob("r*-*-*-*-*-*-*")):
        if path.is_dir() and (path / "complete.json").exists():
            rows[path.name] = load(path)
    verify(rows, "no measurements")
    results = [timing(x) for x, _ in rows.values()]
    pairs = []
    checks = []
    by_purpose = defaultdict(list)
    for key, (x, data) in rows.items():
        spec = x["config"]
        ref = official(x, data, home / "review")
        if ref is not None:
            checks.append(ref)
        by_purpose[spec["phase"], spec["width"], spec["origin"]].append(key)
    for group in by_purpose.values():
        for left in group:
            a = rows[left][0]["config"]
            for right in group:
                b = rows[right][0]["config"]
                if (a["backend"] == b["backend"] and a["mode"] == "base" and b["mode"] == "prefix") or (
                    a["backend"] in ("cpu", "formal")
                    and b["backend"] == "gpu"
                    and (a["mode"] == "base" or a["mode"] == b["mode"])
                ):
                    pairs.append(paired(rows[left], rows[right]))
    dest.mkdir(parents=True)
    pins = {
        k: replicate_tables.save(dest / (k + ".tsv"), v)
        for k, v in (("timings", results), ("pairs", pairs), ("formal", checks))
        if v
    }
    write_once(
        dest / "index.json",
        dict(base=proof.BASE, proof=proof.PROOF, receipts={k: x["receipt"] for k, (x, _) in rows.items()}, tables=pins),
    )
    for r in pairs:
        print(r["control"], r["test"], r["passed"], round(r["speed"], 4), r["max_grad"], r["max_weights"])
    print("formal checks", len(checks), [r["probe"] for r in checks if not r["passed"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    summarize(args.home, args.dest)
