"""Audit D18-01 from immutable local receipts and NumPy arrays, without opening any teacher shard."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..d17 import audit, audit_epoch, c_config, isolation, plan, route, split
from ..d17 import growth_screen as growth
from ..d17 import trajectory_audit as tr
from ..d17.audit_c import unseal
from ..d17.split import require, sha
from . import fit_plan as fp
from .audit import E6, OLD, read

JOB = "17877016"
CODE = "91fed85f49781976b26fcc114975f57dfbba1a4d"
NORMALIZATION = "3be3b34aa425415d37429049d074bf82634022673a2cea72c705c90fb5b1ab63"
BASES = {
    6: (E6, "8fd764e48b7b1ef61922007380a3d2e3979bbb4e63a7e1052930fc4d70c00cab"),
    8: (
        "a8f4953f08c4df6c0914917b041a9b7d64f048d99837e3f5ff5a1cccff354278",
        "f0947f8d0027d4843f9ad3febb52163d5acd8a5420ce5468f4945c1244d64c2b",
    ),
}
BASE, OTHER = "D17-C-06", "D17-C-08"


def inputs(old):
    train = route.read(old / "routes", "train", audit.RELEASE)
    val = route.read(old / "routes", "validation", audit.RELEASE)
    c_config.verify_training(train, audit.RELEASE)
    receipts = {(s, w["first"]): w["receipt"] for s, item in train.items() for w in item["row"]["windows"]}
    require(len(receipts) == 5350 and len(val) == 67 and not train.keys() & val.keys(), "split")
    src = old / "fit-c-01/evidence"
    read(src / "normalization.json", NORMALIZATION)
    original = unseal(src / "binding.json")
    require(
        original["code"] == OLD and original["loss"] == c_config.binding() and original["stats"] == NORMALIZATION,
        "D17-C settings",
    )
    results = {}
    directory = old / "fit-c-06-15/evidence"
    for n, (wpin, vpin) in BASES.items():
        weights = directory / f"epoch-{n:02}.npz"
        signed = directory / f"validation-{n:02}.json"
        require(sha(weights.read_bytes()) == wpin and sha(signed.read_bytes()) == vpin, "historical reference")
        data = unseal(signed)
        require(data["weights"] == wpin and data["results"]["strict"] == 67, "historical validation")
        results[f"D17-C-{n:02}"] = data["results"]
        with np.load(weights, allow_pickle=False) as z:
            require(int(z["step"]) == 168 * n and json.loads(z["record"].tobytes())["binding"] == original, "old step")
            if n == 6:
                w = z["weights"]
                zeros = np.zeros_like(w)
                fresh = audit.fingerprint(dict(weights=w, first=zeros, second=zeros, step=np.array(0, np.int64)))
    return receipts, val, results, fresh


def verify_binding(folder, fresh, smoke=False):
    b = unseal(folder / "binding.json")
    r = read(folder / "runtime.json")
    require(
        b["code"] == r["overlay"] == CODE
        and b["parent"] == r["base"] == OLD
        and b["source"] == audit.RELEASE
        and b["split"] == split.PIN
        and b["teacher"] == route.BIND
        and b["physical"] == route.BIND["physical"]
        and b["scale"] == c_config.binding()
        and b["stats"] == NORMALIZATION
        and b["source_weights"] == E6
        and b["fresh"] == fresh
        and b["lr"] == fp.LR
        and b["clip"] == 1.0
        and b["decay"] == 1e-4
        and b["adam"] == "new"
        and b["architecture"] == "D17"
        and b["policy"] == isolation.POLICY
        and b["orders"] == list(fp.PINS)
        and b["seeds"] == list(range(fp.SEED, fp.SEED + 3))
        and b["x64"]
        and b["jax"] == r["jax"] == "0.4.38"
        and b["epochs"] == 3
        and b["batch"] == 32
        and (b["water_days"], b["carbon_days"], b["update_days"]) == (1, 365, 1825)
        and r["device"] == b["device"],
        "D18-01 protocol",
    )
    if smoke:
        require(
            b["kind"] == "D18-01-smoke"
            and b["smoke"] == ["239.0-113.0", "229.0-117.0"]
            and r["mode"] == "fit-smoke"
            and r["device"] == "cpu"
            and b["width"] == 3,
            "CPU trial",
        )
    else:
        require(
            b["kind"] == "D18-01"
            and not b["smoke"]
            and b["width"] == 32
            and b["evaluation_batch"] == 16
            and r["mode"] == "fit-three"
            and r["job"] == JOB
            and "V100" in r["device"],
            "published protocol",
        )
    return b


def snapshot(path, b, e, previous, history, receipts, meta=None):
    digest = sha(path.read_bytes())
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in ("weights", "first", "second", "step")}
        live = {k[5:]: z[k] for k in z.files if k.startswith("live.")}
        record = json.loads(z["record"].tobytes())
        require(len(z.files) == 5 + len(live), "unexpected fields")
    rows = record["rows"]
    stats = fp.verify_epoch(b, e, rows)
    require(record["binding"] == b and record["epoch"] == e and record["audit"] == stats, "receipt")
    require(
        rows[0]["before"] == previous
        and int(a["step"]) == rows[-1]["step"]
        and a["step"].dtype == np.int64
        and a["step"].shape == ()
        and all(a[k].shape == (357857,) and a[k].dtype == np.float64 for k in ("weights", "first", "second"))
        and (a["second"] >= 0).all()
        and audit.fingerprint(a) == rows[-1]["after"],
        "state",
    )
    for r in rows:
        require([x["receipt"] for x in r["teacher"]] == [receipts[tuple(k)] for k in r["attempted"]], "teacher")
        np.testing.assert_allclose(
            [r["native"], r["clip"]], [r["gradient"], min(r["gradient"], 1.0)], rtol=2e-11, atol=2e-14
        )
    cursor = len(rows)
    require(bool(live) == bool(cursor % 10), "live state at wrong boundary")
    if live:
        require(
            audit.fingerprint(live) == rows[-1]["exit"]
            and all(x.shape[0] == rows[-1]["effective"] for x in live.values()),
            "truncated or wrong live state",
        )
        np.testing.assert_array_equal(live["clock"], 87600 * (cursor % 10))
    summary = dict(
        epoch=e,
        cursor=cursor,
        step=int(a["step"]),
        sha256=digest,
        optimizer=rows[-1]["after"],
        binding=sha(route.encode(b)),
        carry=rows[-1]["exit"] if live else None,
        final=(cursor == len(fp.order(e, b["smoke"]))),
        file=path.name,
    )
    if meta:
        require(dict(summary, serial=meta["serial"]) == meta, "pointer")
    summary["second_moment"] = audit_epoch.second_check(history + rows, a["second"])
    return rows, stats, summary


def check_smoke(folder, fresh, receipts):
    b = verify_binding(folder, fresh, True)
    proof = unseal(folder / "smoke.json")
    require(
        proof["second"] == unseal(folder / "head.json")
        and not proof["promotable"]
        and proof["validation"]["training_probe"]
        and proof["validation"]["passed"] == 1
        and proof["mask"] == [True] * 23 + [False] * 9
        and proof["tail"] == list(map(list, fp.order(1)[-10])),
        "CPU masking",
    )
    prefix = []
    for key in ("first", "second"):
        meta = proof[key]
        rows, stats, _ = snapshot(folder / meta["file"], b, 1, fresh, [], receipts, meta)
        require(rows[:-1] == prefix, "CPU resume")
        prefix = rows
    require(stats == proof["prefix"] and stats["used"] == 4, "CPU exposures")
    return dict(
        cursor=meta["cursor"],
        restored=meta["carry"],
        tail=sum(proof["mask"]),
        effective=stats["used"],
        forecast_sites=proof["validation"]["passed"],
    )


def learning(epoch, rows, stats, elapsed, validation, updates, section):
    batches = []
    for i, r in enumerate(rows):
        batches.append(
            dict(
                epoch=epoch,
                batch=i + 1,
                step=r["step"],
                site_batch=i // 10 + 1,
                first=1961 + i % 10 * 5,
                planned=len(r["attempted"]),
                updated=r["effective"],
                isolated=len(r["failed"]),
                unavailable=len(r["unavailable"]),
                lr=r["lr"],
                loss=r["loss"],
                gradient=r["gradient"],
                clipped=r["gradient"] > 1,
                step_l2=r["step_l2"],
                compute_s=isolation.elapsed(r, "compute_s"),
                wait_s=r["wait_s"],
                wall_s=r["wall_s"],
                sites=" ".join(k[0] for k in r["updated"]),
            )
        )
    peak = max(batches, key=lambda r: r["gradient"])
    note = {
        k: stats[k]
        for k in (
            "steps",
            "planned",
            "readable",
            "used",
            "updated_sites",
            "complete_sites",
            "isolated",
            "clipped",
            "peak",
            "max_ledger",
            "read_s",
            "wait_s",
            "compute_s",
        )
    }
    detail = dict(
        epoch=epoch,
        **note,
        unavailable=len(stats["unavailable"]),
        train_s=elapsed,
        validation_s=validation,
        peak_batch=peak["batch"],
        median_gradient=float(np.median([r["gradient"] for r in rows])),
        total=stats["loss"]["total"],
        **stats["loss"]["means"],
    )
    # These are *training* diagnostics only. Weights change within a trajectory.
    for i, first in enumerate(route.YEARS):
        block = rows[i::10]
        loss = c_config.grouped(block)
        section.append(dict(epoch=epoch, first=first, windows=loss["windows"], total=loss["total"], **loss["means"]))
    updates.extend(batches)
    return detail


def validation(tag, data, index, truth, records):
    passed, strict = tr.validation(data, index, truth)
    if passed:
        np.testing.assert_allclose(data["score"], plan.station_score(data["metrics"]), rtol=1e-11)
    rowset = data["rows"]
    screen, station = growth.panel(rowset, tag)
    for r in station:
        site = r["site"]
        r["negative_days"] = rowset[site]["negative_days"]
        r["severe"] = None
        if r["passed"]:
            # gains() already compares the two equivalent orders of subtraction.
            # Its bias_* names below are reserved for 50-year mean bias.
            for k in growth.POOLS:
                del r["bias_" + k]
            r.update(score=data["station_scores"][site], **rowset[site]["metrics"])
            r["severe"] = r["late_net_abs_AGB"] >= 30 or r["late_net_abs_BGB"] >= 15
            for pool in growth.POOLS:
                # 1995 error plus the following 15 years' net-growth error equals 2010 error.
                baseline = r[f"prediction_{pool}_1995"] - r[f"reference_{pool}_1995"]
                np.testing.assert_allclose(
                    baseline + r["late_net_bias_" + pool], r["end_bias_" + pool], rtol=1e-11, atol=1e-10
                )
    records.extend(station)
    return dict(
        epoch=tag,
        passed=len(passed),
        strict=len(strict),
        score=data["score"],
        failures=data["failures"],
        negative_days={s: t["negative_days"] for s, t in rowset.items() if t["negative_days"]},
        max_ledger=max(r["peak"] for r in rowset.values()),
        near_zero=screen["sites"].split(),
        near_zero_denominator=screen["eligible"],
        severe=[r["site"] for r in station if r["severe"]],
        metrics=tr.endpoints(rowset, passed),
    )


def change(a, b, panels, summary):
    left, right = panels[a], panels[b]
    common = set(left["station_scores"]) & set(right["station_scores"])
    before = set(summary[a]["severe"]) & common
    after = set(summary[b]["severe"]) & common
    deltas = {s: right["station_scores"][s] - left["station_scores"][s] for s in sorted(common)}
    vals = np.asarray(list(deltas.values()))
    ordered = sorted(deltas, key=deltas.get)
    lo = (float(vals.sum()) - vals) / (len(common) - 1) if len(common) > 1 else None
    joint = {}
    for part in growth.POOLS:

        def errors(panel, metric):
            return np.array([panel["rows"][s]["metrics"][metric + "_" + part] for s in sorted(common)])

        growth_old, growth_new = (errors(d, "late_net_abs") for d in (left, right))
        stock_change = errors(right, "mae") - errors(left, "mae")
        delta = growth_new - growth_old
        both = dict(
            improved=int(np.sum((stock_change < 0) & (delta < 0))), worse=int(np.sum((stock_change > 0) & (delta > 0)))
        )
        # 261 was flagged before this run. A sensitivity check never changes selection.
        if "261.0-097.0" in common and len(common) > 1:
            i = sorted(common).index("261.0-097.0")
            both["late_delta_without_261"] = float(np.delete(delta, i).mean())
            sse = float(growth_new @ growth_new)
            both["late_sse_fraction_261"] = float(growth_new[i] ** 2 / sse) if sse else None
        joint[part] = both
    return dict(
        count=len(common),
        joint=joint,
        resolved=sorted(before - after),
        new=sorted(after - before),
        improved_score=sum(t < 0 for t in deltas.values()),
        worse_score=sum(t > 0 for t in deltas.values()),
        score_delta=float(vals.mean()) if common else None,
        omit_one_score_range=[float(lo.min()), float(lo.max())] if lo is not None else None,
        scores={s: deltas[s] for s in ordered},
        metrics=tr.paired_changes(left["rows"], right["rows"], common),
    )


def by_year(panels, common):
    """Annual paired errors, taking the first five-year difference from establishment."""
    if not common:
        return []
    rows = []
    for name, panel in panels.items():
        values = panel["rows"]

        def annual(field):
            return np.asarray([values[s][field] for s in sorted(common)], float)

        error = annual("predicted") - annual("reference")
        padded = np.pad(error, ((0, 0), (1, 0), (0, 0)))
        five = padded[:, 5:] - padded[:, :-5]
        for i in range(50):
            record = dict(epoch=name, year=i + 1961, n=len(common))
            for j, k in enumerate(growth.POOLS):
                record["bias_" + k] = float(error[:, i, j].mean())
                record["mae_" + k] = float(np.abs(error[:, i, j]).mean())
                record["net5_" + k] = float(np.abs(five[:, i - 4, j]).mean()) if i >= 4 else None
            rows.append(record)
        for j, k in enumerate(growth.POOLS):
            for key, array in (("mae_", error), ("net5_mae_", five)):
                np.testing.assert_allclose(
                    np.mean(np.abs(array[:, :, j])),
                    np.mean([values[s]["metrics"][key + k] for s in sorted(common)]),
                    rtol=1e-11,
                    atol=1e-11,
                )
    return rows


def analyze(root, old, through, closed=False):
    receipts, index, panels, fresh = inputs(old)
    folder = root / "evidence/run-01"
    smoke = check_smoke(root / "evidence/r80-smoke", fresh, receipts)
    b = verify_binding(folder, fresh)
    prefix = root / "evidence/gpu-prefix"
    marker = unseal(prefix / "head.json")
    early, _, gpu = snapshot(prefix / "slot-1.npz", b, 1, fresh, [], receipts, marker)
    require(len(early) == 5 and len(early[0]["updated"]) == 32, "real first carry")
    start = panels[BASE]
    schedule = plan.start()
    schedule["best"] = dict(epoch=-1, score=start["score"], passed=67, station_scores=start["station_scores"])
    selected = dict(epoch=0, score=start["score"], pin=E6, strict=67)
    previous = fresh
    history, train, checks, batches, ages = [], [], [], [], []
    for e in range(1, through + 1):
        tag = f"D18-{e:02}"
        meta = unseal(folder / f"epoch-{e:02}.json")
        fit = unseal(folder / f"fit-{e:02}.json")
        val = unseal(folder / f"validation-{e:02}.json")
        rows, stats, check = snapshot(folder / f"epoch-{e:02}.npz", b, e, previous, history, receipts, meta)
        require(
            meta["final"]
            and fit["initial_cursor"] == 0
            and check["step"] == e * 170
            and stats == fit["audit"]
            and fit["weights"] == val["weights"] == meta["sha256"]
            and not schedule["stop"],
            "incomplete epoch",
        )
        if e == 1:
            require(early == rows[:5], "first endpoint does not contain GPU prefix")
            probe = rows[0]["probe"]
            require(
                probe["weight"]["finite"] == probe["clip"]["finite"] == 357857
                and probe["entry"]["finite"] == probe["entry"]["n"],
                "device gradient gate",
            )
        panels[tag] = val["results"]
        schedule = plan.decide(schedule, 170, panels[tag])
        require(schedule == val["next"], "selection")
        if panels[tag]["strict"] == 67 and panels[tag]["score"] < selected["score"]:
            selected = dict(epoch=e, score=panels[tag]["score"], pin=meta["sha256"], strict=67)
        check.update(
            isolated=[f for r in rows for f in r["failed"]],
            unavailable=stats["unavailable"],
            incomplete={
                s: stats["updated_by_site"].get(s, 0) for s in fp.sites(e) if stats["updated_by_site"].get(s, 0) != 10
            },
        )
        train.append(learning(e, rows, stats, fit["wall_s"], val["wall_s"], batches, ages))
        checks.append(check)
        history.extend(tr.norms(rows))
        previous = check["optimizer"]
    truth, sites = {}, []
    summary = {k: validation(k, d, index, truth, sites) for k, d in panels.items()}
    common = set.intersection(*(set(d["station_scores"]) for d in panels.values()))
    comparisons = {a + "__" + k: change(a, k, panels, summary) for a in (BASE, OTHER) for k in panels if k != a}
    report = dict(
        through=through,
        job=JOB,
        code=CODE,
        parent=OLD,
        fresh=fresh,
        smoke=smoke,
        gpu_prefix=gpu,
        train=train,
        endpoints=checks,
        validation=summary,
        common=sorted(common),
        paired=comparisons,
        strict_recommendation=selected,
        original_best=schedule["best"]["epoch"] + 1,
    )
    if len(common) < 67:
        report["matched"] = {k: tr.endpoints(d["rows"], common) for k, d in panels.items()}
    if closed:
        require(through == 3, "terminal results needed")
        status = unseal(folder / "complete.json")
        choice = unseal(folder / "selection.json")
        require(
            unseal(folder / "head.json") == choice["last"] == status["last"] == meta
            and status["fresh"] == fresh
            and status["job"] == JOB
            and status["test_targets"] == 0
            and choice["original_best"] == report["original_best"]
            and status["selected"] == choice["strict_recommendation"] == selected,
            "final identity",
        )
        slots = {}
        for i in (0, 1):
            path = folder / f"slot-{i}.npz"
            prefix, _, slot = snapshot(path, b, through, checks[-2]["optimizer"], history[:-170], receipts)
            require(prefix == rows[: len(prefix)] and len(prefix) in (160, 165), "rolling recovery")
            slots[path.name] = slot
        require({s["step"] for s in slots.values()} == {500, 505}, "slots")
        report["recovery"] = slots
    return report, sites, batches, ages, by_year(panels, common)


def export(out, report, sites, batches, ages, annual):
    out.mkdir(parents=True, exist_ok=False)
    overview = []
    for name, s in report["validation"].items():
        r = dict(
            epoch=name,
            strict=s["strict"],
            passed=s["passed"],
            score=s["score"],
            low=len(s["near_zero"]),
            severe=len(s["severe"]),
        )
        if s["metrics"]:
            r.update(s["metrics"]["metrics"])
            r.update({key + "_r2": v["r2"] for key, v in s["metrics"]["cross"].items()})
        overview.append(r)
    pairs = []
    for label, p in report["paired"].items():
        for key, v in p["metrics"].items():
            pairs.append(dict(pair=label, metric=key, **v))
    for key, table in (
        ("validation", overview),
        ("by_site", sites),
        ("paired", pairs),
        ("updates", batches),
        ("training", report["train"]),
        ("age", ages),
        ("by_year", annual),
    ):
        if table:
            growth.write_tsv(out / f"{key}.tsv", table)
    (out / "verified.json").write_bytes(route.encode(report) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("d17", type=Path)
    parser.add_argument("--through", type=int, choices=range(4), default=3)
    parser.add_argument("--closed", action="store_true")
    parser.add_argument("--export", type=Path)
    a = parser.parse_args()
    report, sites, steps, ages, annual = analyze(a.root, a.d17, a.through, a.closed)
    if a.export:
        export(a.export, report, sites, steps, ages, annual)
    print("smoke", report["smoke"])
    for row in report["train"]:
        print(row)
    for name, r in report["validation"].items():
        x = r["metrics"].get("metrics", {})
        print(
            name,
            r["strict"],
            r["passed"],
            r["score"],
            [
                round(x[k + "_" + pool], 5)
                for k in ("mae", "net5_mae", "late_net_abs", "end_abs")
                for pool in growth.POOLS
                if x
            ],
            r["near_zero"],
            len(r["severe"]),
        )
    print("selected", report["original_best"], report["strict_recommendation"])


if __name__ == "__main__":
    main()
