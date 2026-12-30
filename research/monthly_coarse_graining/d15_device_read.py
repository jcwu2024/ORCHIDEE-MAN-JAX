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

DRIVERS = {
    "r01": (
        "29ae6f94de810bdb4e697a42e33e9d9b17256637",
        "00d730230aa5af17a23dccfa393c43f6b275a8cbf0ba96c01ee358d2762f864f",
    ),
    "r03": (
        "c12f3ee34638ba560630f12fb9801d11d06d75d1",
        "5013a33071fce4171be916db7cf29fac7aef614121ee378bb5e85fc7de33a2db",
    ),
    "r04": (
        "67b3cb94ee0467ad13f14309b3e289ccf931f1e7",
        "78784e9358ca39110cf41a82dc34080dc0ec3490c3bc2f9eef169156a541ca4b",
    ),
    "r05": (
        "606f041bd75824e70a2e65f8a220655bcd1c337d",
        "54c6498e97343c0db2355abd1b00c6141028db83d52f9e79c9997ceb514c5bef",
    ),
}
FAILED_TRACES = {
    "base": "906b8d6b01ebfe09fc86a214683ef398867ea2ee8f07e7dd2cfec5d548c1998d",
    "prefix": "2df58456592cdf45cb9c2254f2cc089d6450497db0cb8970c2579e3cea117ddf",
}
JOBS = {"r03": "17806350", "r05": "17806553"}


def load(path):
    item, pin = teacher50_store.sealed(path)
    cfg = item["config"]
    k = cfg["phase"] + "1"
    spec, order = plan.schedule(k)
    n = cfg["width"]
    control_only = cfg["version"] == "r03" and cfg["backend"] == "cpu" and n == 32 and k == "A1"
    if cfg.get("job") or cfg["backend"] == "gpu":
        verify(
            cfg.get("job") == JOBS[cfg["version"]] and cfg["backend"] == "gpu" and "V100" in item["runtime"]["device"],
            "unregistered device",
        )
        if cfg["version"] == "r05" and cfg["width"] == 8 and cfg["phase"] == "A":
            verify("skip" in item["profile"], "unexpected profiler run")
    expected = order[-1] if n == 3 else sum(order, [])[:n]
    verify(
        item["base"] == proof.BASE
        and DRIVERS[cfg["version"]] == (item["driver"], item["files"])
        and item["proof"] == proof.PROOF
        and cfg["key"] == path.name
        and item["seed"] == plan.INIT
        and item["stations"] == expected
        and set(item["pins"]) == set(expected)
        and item["lr"] == spec.rate
        and item["interval"] == spec.step_years
        and item["detach"] == spec.detach_days
        and len(item["replays"]) == (1 if control_only else 3)
        and (not (path / "failure.json").exists()),
        "wrong experiment",
    )
    if cfg["mode"] == "prefix":
        verify(item["root_check"]["pass_1e8"], "root fixture")
    if "warm_hlo" in item.get("profile", {}):
        plan.data.checked(path / "warm.hlo.gz", item["profile"]["warm_hlo"])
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


def second(path, item):
    p = item["pipeline"]
    if p.get("failure"):
        return dict(probe=path.name, failure=p["failure"]), None
    event = p["prefetch_second"]
    clocks = [] if item["config"]["phase"] == "P" else [17520 * j for j in range(6, 11)]
    verify(
        p["control"]["pass_1e8"]
        and p["offset"] == item["interval"] * 365
        and p["prefetch_first"]["accepted"]
        and p["prefetch_first"]["count"] == 1
        and all(
            v["accepted"] and v["count"] == 2 and v["clocks"] == clocks and v["issues"] == [None] * 5
            for v in (event, p["serial"])
        ),
        "prefetch crossed an update boundary incorrectly",
    )
    with np.load(plan.data.checked(path / "second.npz", p["vectors"]), allow_pickle=False) as z:
        data = dict(z)
    verify(int(data["adam_0"]) == 2 and all(np.isfinite(x).all() for x in data.values()), "second update")
    row = dict(
        probe=path.name,
        offset_days=p["offset"],
        count=event["count"],
        end_clock=clocks[-1] if clocks else "",
        second_serial_s=p["serial_second_s"],
        prefetch_pair_s=p["prefetch_pair_s"],
        prefetch_second_s=event["elapsed_s"],
        prefetch_wait_s=p["residual_wait_s"],
        prefetch_max=max(p["control"]["max_abs"].values()),
        peak_bytes=item["pipeline_memory"]["device"].get("peak_bytes_in_use", ""),
    )
    return row, data


def timing(x):
    b = x["build"]
    trials = x["replays"]
    s = x["config"]
    years = x["interval"]
    hot = median(v["elapsed_s"] for v in trials[1:]) if len(trials) > 1 else None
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
        paired_input_check_s=x.get("paired_input_check_s", 0.0),
        input_pin=x["input_pin"],
        job=s.get("job"),
        numpy=x["runtime"]["numpy"],
        pack_s=x["input"]["pack_s"],
        transfer_s=x["input"]["transfer_s"],
        lower_s=sum(v["lower_s"] for v in b.values()),
        compile_s=sum(v["compile_s"] for v in b.values()),
        cold_wall_s=x["first_wall_s"],
        hot_1_s=trials[1]["elapsed_s"] if hot else None,
        hot_2_s=trials[2]["elapsed_s"] if hot else None,
        hot_s=hot,
        hot_station_years_s=s["width"] * years / hot if hot else None,
        hot_adam_s=median(v["adam_s"] for v in trials[1:]) if hot else None,
        peak_mib=x["memory"]["peak_mib"],
        device_peak_bytes=x["memory"]["device"].get("peak_bytes_in_use", ""),
        receipt=x["receipt"],
    )


def paired(a, b, *, step=1):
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
    if step == 2:
        verify(left["pipeline"]["input"] == right["pipeline"]["input"], "prefetch does not match")
    compare = sapling_compare.diff(x, y)
    verify(
        set(compare) == {"weights", "grad", "adam", "carry", "discrete", "support", "loss"}, "not all fields compared"
    )
    ok = all(v["integers"] and v["max_abs"] <= 1e-8 for v in compare.values())
    hot = timing(left)["hot_s"]
    return dict(
        control=left["config"]["key"],
        test=right["config"]["key"],
        passed=ok,
        step=step,
        speed=hot / timing(right)["hot_s"] if hot and step == 1 and timing(right)["hot_s"] else None,
        **{"max_" + k: s["max_abs"] for k, s in compare.items()},
        **{"exact_" + k: s["integers"] for k, s in compare.items()},
        grad_rel_l2=compare["grad"]["rel_l2"],
    )


def official(item, data, review, step=1):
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
    event = batch["detail"]["intervals"][step - 1]
    sample = item["replays"][0] if step == 1 else item["pipeline"]["serial"]
    rate = item["lr"] if key == "P1" else plan.learning_rate(step - 1)
    verify(event["updated"] == [True] and event["learning_rate"] == rate and event["count"] == [step], "wrong event")
    d = {
        "gradient_norm": abs(sample["grad_norm"] - event["grad_norm"][0][0]),
        "update_norm": abs(sample["update_norm"] - event["step_norm"][0][0]),
    }
    segments = batch["detail"]["segments"][5 * (step - 1) : 5 * step]
    verify(len(segments) == 5, "incomplete comparison")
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
        step=step,
        formal_path_s=sum(v["compute_s"] for v in segments) + event["adam_s"],
        input_read_s=batch["read_s"],
        observed_max_delta=max(d.values()),
        passed=max(d.values()) <= 1e-8,
        **d,
    )


def interrupted(home, rows):
    """Report pre-trace observations separately. Never award a seal or expand from them."""
    results = []
    for mode, pin in FAILED_TRACES.items():
        key = f"r03-gpu-{mode}-A-8-pilot-01"
        path = home / "device" / key
        if not path.is_dir():
            continue
        item = plan.jread(plan.data.checked(path / "failure.json", pin))
        verify(
            not (path / "complete.json").exists()
            and "profile(timer, dest)" in item["traceback"]
            and "CUDA_ERROR_ILLEGAL_ADDRESS" in item["traceback"]
            and len(item["replays"]) == 3
            and all(r["accepted"] and r["count"] == 1 for r in item["replays"]),
            "unexpected failure",
        )
        with np.load(plan.data.checked(path / "vectors.npz", item["digest"]), allow_pickle=False) as z:
            data = dict(z)
        item["receipt"] = None
        cpu = rows["r01-cpu-base-A-8-pilot-01"]
        recovery = rows.get(f"r05-gpu-{mode}-A-8-pilot-01")
        sources = (cpu,) if recovery is None else (cpu, recovery)
        for source in sources:
            results.append(dict(failure=pin, status="failed_during_extra_profile", **paired(source, (item, data))))
    return results


def rain_audit(rows, home):
    ref = rows.get("r05-cpu-base-P-32-pilot-01")
    if ref is None:
        return []
    control = ref[0]
    plan.data.checked(home / "device" / control["config"]["key"] / "rain.npz", control["rain"]["sha256"])
    checks = []
    for k, (item, _) in rows.items():
        c = item["config"]
        if c["phase"] != "P":
            continue
        digest = control["rain"]["first"][str(c["width"])]
        aligned = item["input_pin"] == digest
        expected_raw = c["backend"] == "gpu" and c["version"] == "r03"
        verify(aligned != expected_raw, "unexpected conditional input")
        rain = item.get("rain", {})
        if c["backend"] == "gpu" and c["version"] == "r05":
            verify(rain["first"] == digest and rain["source"] == control["receipt"], "wrong precipitation control")
            if c["width"] == 8:
                original = rows[f"r03-gpu-{c['mode']}-P-8-pilot-01"][0]
                verify(rain["raw"] == original["input_pin"], "different original rain sample")
        checks.append(
            dict(
                probe=k,
                paired_input=aligned,
                raw_pin=rain.get("raw", item["input_pin"]),
                aligned_pin=item["input_pin"],
                cpu_pin=digest,
                max_rain=rain.get("max_abs"),
                changed=rain.get("changed"),
            )
        )
    return checks


def summarize(home, dest):
    rows = {}
    for path in sorted((home / "device").glob("r*-*-*-*-*-*-*")):
        if path.is_dir() and (path / "complete.json").exists():
            rows[path.name] = load(path)
    verify(rows, "no measurements")
    results = [timing(x) for x, _ in rows.values()]
    pairs = []
    checks = []
    pipeline, extra = [], {}
    by_purpose = defaultdict(list)
    for key, (x, data) in rows.items():
        spec = x["config"]
        # The original P measurements are internally comparable between GPU
        # arms only. They may not support a CPU speed or parity claim.
        unpaired = key.startswith("r03-gpu-") and spec["phase"] == "P"
        ref = None if unpaired else official(x, data, home / "review")
        if ref is not None:
            checks.append(ref)
        if "pipeline" in x:
            rec, more = second(home / "device" / key, x)
            pipeline.append(rec)
            if more:
                extra[key] = x, more
                if ref is not None:
                    checks.append(official(x, more, home / "review", step=2))
        by_purpose[spec["phase"], spec["width"], spec["origin"], unpaired].append(key)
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
                    if left in extra and right in extra:
                        pairs.append(paired(extra[left], extra[right], step=2))
    failed = interrupted(home, rows)
    rain = rain_audit(rows, home)
    evidence = {}
    if (home / "device/slurm").exists():
        from . import d15_telemetry

        evidence = d15_telemetry.collect(home, JOBS, rows)
    dest.mkdir(parents=True)
    pins = {
        k: replicate_tables.save(dest / (k + ".tsv"), v)
        for k, v in (
            ("timings", results),
            ("pairs", pairs),
            ("formal", checks),
            ("pipeline", pipeline),
            ("incomplete", failed),
            ("rain", rain),
            *evidence.items(),
        )
        if v
    }
    write_once(
        dest / "index.json",
        dict(base=proof.BASE, proof=proof.PROOF, receipts={k: x["receipt"] for k, (x, _) in rows.items()}, tables=pins),
    )
    for r in pairs:
        print(
            r["control"],
            r["test"],
            r["step"],
            r["passed"],
            round(r["speed"], 4) if r["speed"] else "-",
            r["max_grad"],
            r["max_weights"],
        )
    print("formal checks", len(checks), [r["probe"] for r in checks if not r["passed"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    summarize(args.home, args.dest)
