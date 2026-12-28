"""Compare the original 249.0-115.0 rejection to a full-JAX block, without exempting any step."""

import re

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import hybrid_run, native_return
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import digest_state, prepare, transition, verify

from .. import experiment, native_cycle
from . import edge, native, source, trace


def run(args, record):
    plan = edge.plan(args.root)
    db = source.Snapshot(args.root, record)
    s = plan["full_check"]
    case = source.Input(db, s)
    y, first, last = plan["window"]
    offset = (y - 1961) * 17520
    verify(s in db.failed and y == 1962 and first == 19 and last == 21, "original event")

    def get(link, label):
        name, pin = link
        verify(re.fullmatch(label + r"-\d{2}", name), "boundary link")
        folder = args.root / source.OUT / name
        verify(folder.resolve().parent == (args.root / source.OUT).resolve(), "study boundary")
        r = store.sealed(folder, pin)[0]
        verify(
            r["diagnostic"]
            and not r["usable_for_restart"]
            and r["snapshot"] == source.PIN
            and r["plan"] == edge.PLAN
            and r["runtime"] == record["runtime"]
            and r["physics"] == record["physics"]
            and r["atlas_sources"]["edge.py"] == record["atlas_sources"]["edge.py"],
            "unmatched study",
        )
        return folder, r

    base, ref = get(args.pair, "edge_year")
    verify(
        ref["through"] == 1961
        and ref["last_clock"] == offset
        and ref["site"] == s
        and ref["identity"] == case.identity
        and ref["inputs"] == case.pins["input"],
        "native origin",
    )
    row, daily, _, _ = pairs.native_year(base / "1961", 1961, case.weather, ref["annual"], "-", 0.0)
    old = pairs.checkpoint(base / "1961", "final", row["final"], offset, 17519, row["njsc"])
    verify(digest_state(old) == row["final_state"] and row["final"] == ref["final"], "native handoff")
    record.update(
        plan=edge.PLAN,
        year=y,
        site=s,
        identity=case.identity,
        inputs=case.pins["input"],
        pair=args.pair,
        window=args.window,
        diagnostic=True,
        usable_for_restart=False,
        room=native.budget(),
    )
    paper = case.weather["paper"]
    cfg, ctx, checks = prepare(args.root, args.output, dict(paper, year=y), case.deck, 1.0)
    init = transition(cfg, ctx, old, y, 1)
    verify(init.ready_for_day_end_state, "native new year")
    ctx, enter = init.prepared_context, init.day_end_state
    verify(
        native_return.effective(ctx, paper["parameter_readback"], paper["arjv"]) == case.weather["effective"]
        and int(enter.source_clock_runtime.last_applied_istp) == offset + 48
        and int(enter.tstep) == 47
        and ctx.ok_freeze_cwrr
        and ctx.ok_explicitsnow,
        "effective native options and time",
    )
    met = hybrid_run.source_year(args.root, ctx, y, offset)
    verify(all(met[k] == case.weather["years"][1][k] for k in ("first_forcing", "co2", "forcing_sha256")), "forcing")
    verify(checks == case.weather["checks"], "configuration identity")
    record.update(checked=checks, met=met, origin=row["final"], january=digest_state(enter))
    start, stop = offset + 48 * (first - 1) + 1, offset + 48 * last
    drivers, _ = case.forcing(days=True)
    native_cycle.release()
    observed = trace.blocks(record, cfg, ctx, enter, y, (start, stop), expected=drivers)
    verify(
        not observed["snow"].any()
        and not observed["snowdz"].any()
        and not observed["exit_snowdz"].any()
        and record["count"] == 28,
        "snow or coverage",
    )
    ledger = np.vstack((daily, np.asarray(hybrid_run.daily(init)), observed["days"]))
    record["native_budget"] = hybrid_run.audit(ledger, 0.0)
    record["last_reference_clock"] = int(len(ledger) * 48)
    # Open the Compact measurements only after the independent reference has finished.
    path, test = get(args.window, "edge")
    control = test["sites"][s]
    verify(
        control["source"] == plan["selection"][s]
        and control["identity"] == case.identity
        and control["clock"] == plan["limit_clock"]
        and not control["control"]["bits_different"],
        "identity",
    )
    compact = pkg.read_npz(path / (s + ".npz"), control["observations"])
    stop = control["clock"]
    n = stop - start + 1
    days = (stop - 1) // 48
    verify(n > 0 and len(compact["days"]) == days and start + len(compact["clock"]) - 1 == stop, "prefix")
    raw = {k: observed[k][:n] for k in ("clock", "temp_air", *edge.FIELDS)}
    for k in ("clock", "temp_air"):
        np.testing.assert_array_equal(raw[k], compact[k])
    record.update(
        end_at=stop,
        reference=edge.marker(raw),
        compact=edge.marker(compact),
        daily=pairs.check.ten(ledger[:days], compact["days"]),
        state=pairs.state_score({k: raw[k] for k in edge.FIELDS}, {k: compact[k] for k in edge.FIELDS}),
        final=pairs.state_score({k: raw[k][-1:] for k in edge.FIELDS}, {k: compact[k][-1:] for k in edge.FIELDS}),
        observed=store.saved(args.output / "window.npz", dict(**raw, days=ledger[:days])),
    )
    db.finish()
    print(s, record["daily"]["over_days"], record["state"]["beyond"], record["reference"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, comparisons=True)
