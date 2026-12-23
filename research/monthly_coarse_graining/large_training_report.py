"""Verify D3 schedule, history, Adam restarts and exported final weights. Summarize complete passes only."""

from pathlib import Path

import numpy as np

from . import large_checkpoint as ck
from . import large_cost_report as checks
from . import large_fit as fit
from . import large_run as run
from . import large_schedule as plan
from . import teacher50_store as store
from .delivery_capture import sha, verify

AUX = (
    "supply_mask",
    "wet_mask",
    "supply",
    "growth",
    "qsurf",
    "temperature",
    "humidity_profile",
    "wet_amount",
    "moisture",
    "roots",
)
MAIN = ("daily_flux", "monthly_flux", "annual_flux", "stock", "end_stock")


def validate(history, roster, kind):
    """Match every optimizer step to independently reconstructed sites, arms, lengths and terms."""
    expected = plan.schedule(roster, kind)
    verify(len(history) == len(expected), "incomplete update history")
    joint = kind == "joint"
    for i, (r, key) in enumerate(zip(history, expected, strict=True), 1):
        days = (roster[key[1]]["last"] - 1960) * 365
        verify(r["step"] == i and tuple(r["key"]) == tuple(key) and r["days"] == days, "incorrect sampled trajectory")
        for t in [r, r["read"], r["compute"]]:
            checks._timing(t)
        verify(r["wall_s"] >= r["compute"]["wall_s"] + r["read"]["wall_s"], "update timing")
        v = r["terms"]
        verify(len(v) == (15 if joint else 10) and len(r["summary"]) == (9 if joint else 2), "loss layout")
        for a in (v, r["summary"], [r["loss"], r["grad_norm"], r["update_norm"]]):
            verify(np.isfinite(a).all(), "nonfinite optimizer or loss")
        verify(min(r["grad_norm"], r["update_norm"]) >= 0, "optimizer norm")
        expected_loss = np.mean(v[-10:]) + (np.mean(v[:5]) if joint else 0)
        checks._same(r["loss"], expected_loss, "loss recombination")
        if joint:
            verify(0 <= r["summary"][7] < 1.0e-8 and 0 <= r["summary"][8] <= days, "daily carbon checks")


def curve(history, n, kind):
    """One-to-one, unweighted station passes. Record raw norms before clipping."""
    verify(n > 0 and len(history) % n == 0, "partial station pass")
    out = []
    for start in range(0, len(history), n):
        part = history[start : start + n]
        gn = np.asarray([s["grad_norm"] for s in part])
        terms = np.mean([s["terms"] for s in part], axis=0)
        joint = kind == "joint"
        item = dict(
            phase=kind,
            cycle=1 + start // n,
            steps=n,
            years=sum(s["days"] for s in part) // 365,
            loss=float(np.mean([v["loss"] for v in part])),
            water=float(np.mean(terms[-10:])),
            carbon=float(np.mean(terms[:5])) if joint else None,
            grad_median=float(np.median(gn)),
            grad_max=float(gn.max()),
            clipped=int((gn > 1).sum()),
            zero_gradients=int((gn == 0).sum()),
            zero_updates=sum(s["update_norm"] == 0.0 for s in part),
            live_peak=max(x["summary"][7] for x in part) if joint else None,
            negative_days=int(sum(x["summary"][8] for x in part)) if joint else None,
            read_s=sum(x["read"]["wall_s"] for x in part),
            compute_s=sum(x["compute"]["wall_s"] for x in part),
            step_wall_s=sum(x["wall_s"] for x in part),
        )
        for key, value in zip(AUX, terms[-10:], strict=True):
            item["loss_" + key] = float(value)
        for i, key in enumerate(MAIN):
            item["loss_" + key] = float(terms[i]) if joint else None
        out.append(item)
    return out


def check_files(folder, row, history):
    """Tie all sealed intermediate checkpoints to their saved history and raw arrays."""
    known = row["checkpoints"]
    paths = ck.published(folder)
    verify([int(p.name[5:]) for p in paths] == [int(k) for k in known], "checkpoint sequence")
    sig = ck.fingerprint(fit.binding(row))
    verify(row["binding"] == fit.binding(row) and row["last"]["signature"] == sig, "training signature")
    for path, (step, digest) in zip(paths, known.items(), strict=True):
        stamp, _ = store.sealed(path, digest)
        verify(
            stamp["step"] == int(step)
            and stamp["signature"] == sig
            and stamp["history"] == ck.fingerprint(history[: int(step)]),
            "intermediate checkpoint",
        )
        for name in ("network", "adam"):
            verify(sha((path / (name + ".npz")).read_bytes()) == stamp[name], "checkpoint contents")
    verify(known[str(len(history))] == row["last"]["digest"], "terminal checkpoint")


def first_step(folder, record, norm, expected):
    """Check the exact initialization of weights and the reset optimizer on fresh attempts."""
    import jax

    if "resumed" in record:
        initial = record["resumed"]
        before = folder.parent / initial["source"]
        actual, _ = store.sealed(ck.published(before)[-1], initial["checkpoint"])
        after, _ = store.sealed(ck.published(folder)[0], record["checkpoints"][str(initial["step"])])
        verify(after == actual, "restart did not retain the last committed weights and Adam state")
        return
    p, stamp = ck.load(folder, record["checkpoints"]["0"], record["last"]["signature"], 0, record["model"], norm)
    jax.tree.map(np.testing.assert_array_equal, expected, p)
    init, _ = fit.shared_fit.optimizer(record["rate"])
    clean = init(p)
    actual = fit.shared_fit.load_tree(folder / ck.name(0) / "adam.npz", stamp["adam"], clean)
    jax.tree.map(np.testing.assert_array_equal, actual, clean)


def receipt(r, pin):
    return dict(report=pin, **{k: r[k] for k in ("git", "cpu", "wall_s", "cpu_s", "peak_mib")})


def collect(root, cohort, model, joint_pin):
    """Read only a terminal fit, with an externally supplied pin and both predecessors."""
    root = Path(root)
    joint = fit.stage_record(root, cohort, model, "joint", joint_pin)
    cond = fit.stage_record(root, cohort, model, "conditional", joint[1]["previous"])
    check = fit.stage_record(root, cohort, model, "check", cond[1]["previous"])
    c = check[1]
    ds, norm, prep = run.prepared(root, cohort, c["release"], c["prepare"])
    verify(
        c["admission"] == fit.gate(root, model, c["runtime"])
        and c["parameters"] == fit.cost.COUNTS[model]
        and c["norm"] == fit.data.encode(norm)
        and c["previous"] is None,
        "probe binding",
    )
    evidence = checks._probe(check[0], c, True)
    proof = dict(
        check=receipt(c, check[2]),
        probe=evidence,
        release=c["release"],
        prepare=prep,
        model=model,
        cohort=cohort,
        sites=len(ds.sites),
        parameters=c["parameters"],
        schedules={},
    )
    expected = ck.large_boundary.initialize(model, seed=plan.SEED)
    curves = []
    for kind, (folder, row, pin) in zip(plan.PASSES, (cond, joint), strict=True):
        verify(
            all(row[k] == c[k] for k in ("parameters", "release", "prepare", "norm", "admission", "runtime")),
            "changed setup",
        )
        verify(
            row["schedule"] == plan.describe(ds.roster, kind)
            and row["trained_years"] == row["schedule"]["years"]
            and row["rate"] == fit.large_check.RATE[kind],
            "unscheduled training",
        )
        history = ck.history(folder, row["completed"], row["last"]["history"])
        validate(history, ds.roster, kind)
        check_files(folder, row, history)
        first_step(folder, row, norm, expected)
        if kind == "joint":
            verify(row["initial_weights"] == proof["conditional"]["final"], "transition to autonomous training")
        expected, _, stamp = fit.weights(root, cohort, model, kind, pin=pin)
        proof[kind] = dict(
            **receipt(row, pin),
            final=stamp,
            history=row["last"]["history"],
            checkpoints=len(row["checkpoints"]),
            resumed=row.get("resumed"),
        )
        proof["schedules"][kind] = row["schedule"]
        curves.extend(dict(cohort=cohort, model=model, **v) for v in curve(history, len(ds.sites), kind))
    return proof, curves
