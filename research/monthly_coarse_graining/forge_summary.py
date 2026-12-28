"""D10 release tables from checked, immutable training, performance and development receipts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import forge_checkpoint as ck
from . import forge_pool as spec
from . import forge_process, forge_score, forge_timing, forge_train
from . import teacher50_store as store
from .delivery_capture import verify


def inspect_fit(root, arm, stage, data_pin, parent):
    base = ck.home(root, arm, stage)
    probe = stage == "F"
    r, pin = store.sealed(base / "probe" if probe else base)
    info = r["runtime"]
    config = ck.signature(info, arm, stage, parent)
    verify(
        info["dataset"] == data_pin
        and config == r["config"]
        and info["source"] == spec.source(*info["source"])
        and r["pilot"] == probe
        and config["x64"],
        "release identity",
    )
    rows, link = ck.chain(base, config)
    verify(len(rows) == (1 if probe else len(config["order"])) and link == r["last"], "wrong batch chain")
    summary = forge_train.summarize(rows)
    verify(all(r[key] == value for key, value in summary.items()), "coverage drift")
    seen, schedule = summary["coverage"], config["schedule"]
    if not probe:
        verify(set(seen) == set(spec.pool()), "incomplete site ledger")
    good = [x for b in rows for x in b["records"] if x["updated"]]
    for b in rows:
        for j, site in enumerate(b["sites"], 1):
            seen[site].update(position=j, batch_size=len(b["sites"]))
    timings = {k: sum(x[k] for x in good) for k in ("pack_s", "transfer_s", "compute_s", "adam_s")}
    wait = sum(b["capacity"]["wait"] for b in rows)
    result = dict(
        arm=arm,
        stage=stage,
        probe=int(probe),
        parameters=info["nn"],
        seed=config["seed"],
        years=schedule[0],
        reverse_days=schedule[1],
        segments=schedule[2],
        batch=schedule[3],
        tail=len(rows[-1]["sites"]),
        learning_rate=schedule[4],
        pool_sites=len(spec.pool()),
        planned_sites=len(config["order"][0]) if probe else len(spec.pool()),
        seen=r["seen"],
        any_update=r["any_update"],
        full_update=r["full_update"],
        batches=len(rows),
        failed_batches=len(r["failed_batches"]),
        updates=r["step"],
        opportunities=r["opportunities"],
        station_days=r["station_days"],
        online_loss=r["mean_loss"],
        wall_s=r["wall_s"],
        cpu_s=r["cpu_s"],
        resumed_batches=info["resumed_batches"],
        batch_seconds=r["wall_all_batches_s"],
        wait_s=wait,
        read_s=r["read_s"],
        **timings,
        peak_mib=r["peak_mib"],
        pin=pin,
        last=r["last"],
        state=rows[-1]["state"],
    )
    if stage != "P" and good:
        closure = max(np.max(np.asarray(x["diagnostics"])[:, :, 7]) for x in good)
        verify(closure < 1e-8, "carbon drift")
        result.update(max_balance=float(closure))
    return result, seen


def training(root, data, data_pin, initial):
    rows, by_site, parents = [], {}, {}
    for arm in spec.ARMS:
        parent = initial
        for stage in spec.STAGES:
            r, sites = inspect_fit(root, arm, stage, data_pin, parent)
            rows.append(r)
            parent = r["pin"]
            parents[arm + "-" + stage] = parent
            for site, values in sites.items():
                v = by_site.setdefault(site, dict(site=site, soil=data["rows"][site]["soil"]))
                for k in ("batch", "position", "batch_size", "slots"):
                    verify(v.setdefault(stage + "_" + k, values[k]) == values[k], "different exposure")
                for k in ("tried", "updated", "days"):
                    v[arm + "_" + stage + "_" + k] = values[k]
    verify(len(by_site) == 363, "wrong pool")
    return dict(fit=rows, coverage=[by_site[k] for k in sorted(by_site)]), parents


def years(ref, pred):
    x, y = np.asarray(ref), np.asarray(pred)
    verify(x.shape == y.shape and x.ndim == 3 and x.shape[1:] == (50, 6) and len(x), "development axes")
    gap = y[:, :, :2] - x[:, :, :2]
    verify(np.isfinite(gap).all(), "yearly observations")
    # 1961-65 is a change from the empty stand. No invented target for the first four partial windows.
    extended = np.pad(gap, ((0, 0), (1, 0), (0, 0)))
    net = extended[:, 5:] - extended[:, :-5]
    for t in range(50):
        row = dict(year=1961 + t)
        for j, name in enumerate(forge_score.joint_scores.STOCK):
            row["mae_" + name] = float(abs(gap[:, t, j]).mean())
            row["bias_" + name] = float(gap[:, t, j].mean())
            if t >= 4:
                row["net5_mae_" + name] = float(abs(net[:, t - 4, j]).mean())
        yield row


def development(root, data_pin, parents):
    d = root / spec.OUT / "scores"
    scores, pin = store.sealed(d)
    verify(scores["dataset"] == data_pin and scores["protocol"] == spec.PROTOCOL, "wrong scores")
    rows, historic = forge_score.references(root)
    verify(scores["history"] == historic, "D9 diagnosis")
    for name in forge_score.ENDPOINTS:
        token = forge_score.read_model(root, rows, name, data_pin)
        verify(scores["inputs"][name] == token, "prediction pin")
        model, _ = store.sealed(root / spec.OUT / "eval" / name, token)
        verify(model["binding"]["endpoint"] == parents[name], "unregistered model")
    groups, _ = forge_score.tables(rows)
    verify(groups == scores["summary"], "development recalculation")
    for key, digest in scores["tables"].items():
        verify(spec.digest(d / (key + ".tsv")) == digest, "score table changed")
    series, failures = [], {}
    for name in forge_score.ENDPOINTS:
        for mode in forge_score.ev.MODES:
            counts = Counter(r["models"][name][mode].get("reason", "ok") for r in rows.values())
            failures[name + "-" + mode] = dict(counts)
    for group, r in groups.items():
        scope, reference, mode = group.split("/")
        ids = r["common"]
        if not ids:
            continue
        ref = [rows[s][reference]["annual"] for s in ids]
        for name, detail in r["models"].items():
            pred = [rows[s]["models"][name][mode]["annual"] for s in ids]
            traj = list(years(ref, pred))
            for key in ("mae", "bias", "net5_mae"):
                for stock in forge_score.joint_scores.STOCK:
                    k = key + "_" + stock
                    np.testing.assert_allclose(
                        np.mean([v[k] for v in traj if k in v]), detail["joint"][k], rtol=0, atol=1e-10
                    )
            series.extend(
                dict(scope=scope, reference=reference, mode=mode, common=len(ids), model=name, **v) for v in traj
            )
    return series, dict(receipt=pin, tables=scores["tables"], failures=failures)


def process(base, data, parents, attempt):
    d = base / "process" / f"{attempt:02}"
    run, token = store.sealed(d)
    verify(
        run["weights"] == {a: parents[a + "-J"] for a in spec.ARMS}
        and set(run["sites"]) == set(forge_process.selected(data)),
        "wrong process sites",
    )
    rows, mixed = [], []
    for site, pin in run["sites"].items():
        r, _ = store.sealed(d / site, pin)
        verify(r["batch"] == data["rows"][site]["batch"] and r["weights"] == run["weights"], "mixed station")
        identity = dict(site=site, soil=data["rows"][site]["soil"])
        for stage in ("conditional", "autonomous"):
            for arm in spec.ARMS:
                v = r[stage][arm]
                for start in (0, 35):
                    entry = dict(
                        **identity,
                        arm=arm,
                        stage=stage,
                        first_year=1961 + start,
                        last_year=2010,
                        success=int("annual" in v),
                    )
                    if "annual" in v:
                        for k, values in v["annual"].items():
                            verify(len(values) == 50 and np.isfinite(values).all(), "invalid diagnostics")
                            entry[k] = sum(values[start:]) if k.endswith("_switch") else float(np.mean(values[start:]))
                    rows.append(entry)
        x = dict(**identity, **{k: int("annual" in r["autonomous"][k]) for k in ("m96", "mirror64", "network32")})
        if "precision_effect" in r:
            verify(r["max_double_difference"] <= 1e-8, "double mirror")
            x["max_double_difference"] = r["max_double_difference"]
            for k, v in r["precision_effect"].items():
                if isinstance(v, list):
                    for name, num in zip(forge_score.joint_scores.STOCK, v, strict=True):
                        x[k + "_" + name] = num
                else:
                    x[k] = v
        mixed.append(x)
    return dict(process=rows, precision_rollout=mixed), token


def run(a):
    base = a.root / spec.OUT
    data, pin = spec.catalog(a.root, a.dataset)
    starts, initial = store.sealed(base / "initial", a.initial)
    for key, item in starts["starts"].items():
        verify(spec.digest(base / "initial" / (key + ".npz")) == item["archive"], "origin changed")
    checks = {k: store.sealed(base / k)[1] for k in ("controls/01", "forecast-check/1")}
    tables, parents = training(a.root, data, pin, initial)
    tables["speed"], estimates = forge_timing.speed(base, pin)
    tables["precision"] = forge_timing.mixed(base, pin)
    tables["annual"], forecasts = development(a.root, pin, parents)
    process_tables, diagnosis = process(base, data, parents, a.attempt)
    tables.update(process_tables)
    out = a.output
    out.mkdir(parents=True)
    files = {k: forge_score.tsv(out / (k + ".tsv"), v) for k, v in tables.items()}
    record = dict(
        dataset=pin,
        protocol=spec.PROTOCOL,
        physics=spec.PHYSICS,
        history=spec.HISTORY,
        initial=initial,
        checks=checks,
        fit=parents,
        score=forecasts,
        performance=estimates,
        diagnosis=diagnosis,
        source=spec.source("forge_summary", "forge_timing", "forge_score"),
        tables=files,
    )
    print(store.seal(out, record))
    print(json.dumps(estimates, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--initial", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    run(parser.parse_args())
