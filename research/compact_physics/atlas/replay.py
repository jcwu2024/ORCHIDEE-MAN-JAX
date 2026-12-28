"""Compare complete public runs with a frozen same-station replay. No new simulations."""

import re

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import domain, eco_handoff, experiment, phase_long, scope, unified
from ..evidence import audit, open_case
from . import binding, journal, source

PANEL = {
    "021.0-111.0": "73d22843db6b11da619175ea944ca9b3e7692b3efa241864a8a8c42dec28490c",
    "101.0-091.0": "ad7fb25c3e5584d1bca8925fb7692109f3c34c96cfc7a6e5848a1cb6d5fff03c",
    "101.0-117.0": "ec426e8602fd0e38a9a7cb96075445b13ddddecc69301be745eb8a328c6e3a06",
    "141.0-075.0": "5ebd9eddd7f154d1d6ae05c712fefba9a3c019c0802427916d93b938ed7f9f36",
    "221.0-089.0": "01ee8679cc0063d5c1b0395f4e0190d0d99e3ab9e887723371ce744feac8a136",
    "249.0-113.0": "7d42c1fa61a91e48a80cda630f478518f9c26feba2c64a04c8abeff1d91beeb5",
    "285.0-089.0": "2c5621a2e13c475e2f3064024511f3ea6fe345c2ecacbca0a102a565d21ddc41",
}


def physical(path, r):
    name, pin = r["physical"]
    verify(name == "physical", "physical link")
    v = store.sealed(path / name, pin)[0]
    verify(not v["control"]["bits_different"] and v["identity"] == r["identity"], "instrumentation")
    return path / name, v


def baseline(root, case):
    s = case.site
    if s in PANEL:
        path = root / source.OUT.parent / "20261226-unified" / ("station-" + s + "-01")
        record = store.sealed(path, PANEL[s])[0]
        verify(
            record["site"] == s and record["passed"] and record["reference"] == case.pins["native"], "panel baseline"
        )
        return *physical(path, record), PANEL[s]
    leg = journal.PINS[s]
    return *binding.sealed(root, leg, "forward", s), leg[1]


def compare(old, new):
    """All persisted plain states and daily fields and ten five-year observer blocks."""
    folder, previous = old
    latest, current = new
    changes = {}
    for mode in ("plain", "labels"):
        a, b = previous["runs"][mode], current["runs"][mode]
        verify(a["files"].keys() == b["files"].keys(), "different persisted state keys")
        for name in a["files"]:
            if mode == "labels" and not name.startswith("labels-"):
                continue
            changes[f"{mode}/{name}"] = control.delta(
                phase_long.read(folder / mode, a, name), phase_long.read(latest / mode, b, name)
            )
    return dict(**control.summary(changes), detail={k: v for k, v in changes.items() if v["bits_different"]})


def contributions(native, compact, since):
    """Partition realized carbon increments by the GPP branch, without making a causal attribution."""
    first = (since - 1961) * 365
    a, b = native[first:], compact[first:]
    d = b - a
    positive_a, positive_b = a[:, 0] > 0, b[:, 0] > 0
    out = {}
    for key, selected in (
        ("total", np.ones(len(a), bool)),
        ("native_positive_only", positive_a & ~positive_b),
        ("compact_positive_only", ~positive_a & positive_b),
        ("same_branch", positive_a == positive_b),
    ):
        gpp, npp, maint, growth, seed, death, turnover = d[selected].sum(axis=0)[[0, 1, 4, 5, 7, 8, 9]]
        out[key] = dict(
            days=int(selected.sum()),
            gpp=float(gpp),
            npp=float(npp),
            maintenance=float(maint),
            growth=float(growth),
            loss_to_litter=float(death),
            turnover=float(turnover),
            seed=float(seed),
            net_gC_m2=float(npp + seed - death - turnover),
        )
    stock = d[-1, 6] - (compact[first - 1, 6] - native[first - 1, 6] if first else 0.0)
    out["ledger_residual"] = float(stock - out["total"]["net_gC_m2"])
    return out


def onset(reference, compact, fields):
    """Explain a fixed ten-field result. The selection itself is owned by the original paired gates."""
    gate = audit.ten(reference, compact)
    verify(list(fields) == list(gate["by_field"]), "daily field order")
    over = abs(compact - reference) > 1e-8

    def stamp(i):
        year, d = divmod(int(i), 365)
        return dict(year=1961 + year, day=d + 1, daily_index=int(i) + 1)

    out = {}
    for field, v in zip(fields, over.T, strict=True):
        idx = np.flatnonzero(v)
        out[field] = dict(days=len(idx), first=stamp(idx[0]) if len(idx) else None)
    j = gate["first_failed_day"]
    failure = None
    if j is not None:
        i = j - 1
        failure = dict(
            **stamp(i),
            native=reference[i].tolist(),
            compact=compact[i].tolist(),
            delta=(compact[i] - reference[i]).tolist(),
            exceeded=[f for f, hit in zip(fields, over[i], strict=True) if hit],
            zero_mismatch=bool((reference[i, 0] == 0) != (compact[i, 0] == 0)),
        )
    return dict(by_field=out, first=failure)


def run(args, record):
    db = source.Snapshot(args.root, record)
    name, pin = args.candidate
    s = args.case
    home = args.root / source.OUT
    folder = home / name
    verify(
        s in db.train
        and re.fullmatch(re.escape("station-" + s + "-") + r"\d{2}", name)
        and folder.resolve().parent == home.resolve(),
        "station",
    )
    r = store.sealed(folder, pin)[0]
    case = open_case(args.root, s)
    before, prior, previous_pin = baseline(args.root, case)
    here, fresh = physical(folder, r)
    for receipt in (r, prior, fresh):
        verify(
            receipt["identity"] == case.identity
            and receipt["site"] == s
            and receipt["inputs"] == case.pins["input"]
            and receipt["arm"] == "base"
            and receipt["runtime"] == record["runtime"]
            and receipt["physics"] == record["physics"]
            and (receipt["first_clock"], receipt["last_clock"]) == (1, 876000),
            "replay identity",
        )
    verify(r["reference"] == case.pins["native"] and not r["training_ready"] and not r["registered"], "source pin")
    check = compare((before, prior), (here, fresh))
    result = unified.selected(folder, pin)
    pair = store.sealed(folder / "pair", r["pair"][1])[0]
    verify(
        result.identity == case.identity
        and len(pair["phase_states"]) == 101
        and r["passed"] == (not domain.pair_events(pair) and not pair["phase_beyond"]),
        "gates",
    )
    row = fresh["runs"]["plain"]
    fields = phase_long.read(here / "plain", row, "daily")
    candidate = cold.ledger(fields, row["amount"])
    full = case.full()
    verify(audit.ten(full.days, candidate) == pair["daily"] == r["daily"], "independent score")
    expected = candidate if r["passed"] else full.days
    delta = control.delta(dict(days=expected), dict(days=result.days))
    verify(not delta["bits_different"], "wrong selection")
    if not r["passed"]:
        try:
            unified.example(args.root, folder, pin, last=2010)
        except ValueError as exc:
            verify("no released process labels" in str(exc), "wrong reader rejection")
        else:
            raise AssertionError("fallback cannot issue labels")
    ref, trial = [x[364::365, 2:4] for x in (full.days, candidate)]
    change = (trial[-1] - trial[34]) - (ref[-1] - ref[34])

    # D9 reports 46 rolling five-year differences including the cold zero stock.
    def rolling(a):
        return a[4:] - np.vstack((np.zeros((1, 2)), a[:-5]))

    error = rolling(trial) - rolling(ref)
    verify(error.shape == (46, 2), "rolling five-year differences")
    record.update(
        site=s,
        inputs=case.pins["input"],
        identity=case.identity,
        reference=case.pins["native"],
        station=args.candidate,
        baseline=previous_pin,
        comparison=check,
        selected=result.engine,
        selection_check=delta,
        fallback_blocks_labels=not r["passed"],
        recomputed=pair["daily"],
        onset=onset(full.days, candidate, r["fields"]),
        d7_budget=eco_handoff.budget(full.days, candidate, pair),
        year_end_max_abs=np.abs(trial - ref).max(axis=0).tolist(),
        annual_max_abs=pair["growth"]["max_abs_increment"],
        end_difference=(trial[-1] - ref[-1]).tolist(),
        native=ref[-1].tolist(),
        compact=trial[-1].tolist(),
        annual_ends_native=ref.tolist(),
        annual_ends_compact=trial.tolist(),
        annual_delta_sign_disagreement=np.sum(
            np.sign(np.diff(ref, axis=0)) != np.sign(np.diff(trial, axis=0)), axis=0
        ).tolist(),
        contributions={str(y): contributions(full.days, candidate, y) for y in (1961, 1996)},
        change_2010_minus_1995_delta=change.tolist(),
        five_year_window_max_abs=np.abs(error).max(axis=0).tolist(),
        reference_five_year=rolling(ref).tolist(),
        compact_five_year=rolling(trial).tolist(),
        diagnostic=True,
    )
    if s in scope.ATLAS:
        verify(prior["signed"] == fresh["signed"] and not check["bits_different"], "forward regression")
        case.db.finish()
    db.finish()
    print(
        s,
        result.engine,
        check["bits_different"],
        check["max_abs"],
        record["year_end_max_abs"],
        record["five_year_window_max_abs"],
    )


if __name__ == "__main__":
    experiment.execute(run, cases=(*scope.PANEL, *scope.ATLAS), candidate=True)
