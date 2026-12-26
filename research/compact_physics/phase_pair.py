"""Audited comparison of a sealed phase run with the original D5 or D6 full-JAX station.

The independent producer never opens the reference packets. Reuse the
original clocks, mixed-unit state tolerances, tile-to-grid AE projection,
absolute daily gate, establishment and bitwise instrumentation checks.
"""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import expand_results, hybrid_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_run as blocks
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import domain, experiment, phase_long, phase_window, scope
from .evidence import audit


def station_run(args, record):
    name, pin = args.candidate
    verify(Path(name).name == name and name not in (".", "..", "") and len(pin) == 64, "candidate name and SHA-256")
    folder = args.output.parent / name
    verify(folder.resolve().parent == args.output.parent.resolve(), "campaign boundary")
    report, digest = store.sealed(folder, pin)
    verify(report["site"] == args.case and report["through"] == 2010 and report["arm"] == "base", "candidate scope")
    case, start, _ = phase_window.prepare(args.root, args.case, record, last=2010)
    for k in (
        "runtime",
        "physics",
        "inputs",
        "reference",
        "identity",
        "campaign_table",
        "controls",
        "flags",
        "first_clock",
        "last_clock",
    ):
        verify(report[k] == record[k], "source binding: " + k)
    for f in ("phase_window.py", "phase_scan.py", "phase_long.py", "transition.py", "domain.py", "scope.py"):
        verify(report["sources"][f] == record["sources"][f], "candidate implementation: " + f)
    verify(report["control"] == phase_long.control_checks(folder, report["runs"]), "readout control")
    for label, mode in enumerate(("plain", "labels")):
        row = report["runs"][mode]
        verify(
            row["labels"] == bool(label)
            and row["amount"] == case.weather["seed_gC"]
            and row["njsc"] == case.weather["njsc"],
            "mode",
        )
        verify([v["clock"] for v in row["calls"]] == [48] + [17520 * i for i in range(1, 51)], "source clocks")
        verify([v["kernel"] for v in row["calls"]] == ["first", "364"] + ["365"] * 49, "call sequence")
    record.update(
        candidate=name,
        candidate_sha=digest,
        input_identity=case.identity,
        full=True,
        trace_and_regression=report["control"]["bits_different"] == 0,
    )
    return folder, report, case, start


def profiles(packet):
    h = packet.fields_by_component["hydrol_previous_step_state"]
    np.testing.assert_array_equal(h["snowdz"], 0.0)
    return dict(liquid=h["mcl"][0, :, 3], frozen=h["profil_froz_hydro_ns"][0, :, 3])


def phase_only(fields):
    return {k: fields[k] for k in ("liquid", "frozen")}


def column_only(fields):
    return {k: v for k, v in fields.items() if k.startswith("column.")}


def recheck_blocks(folder, report, start):
    """Recover dawn labels, recompute AE areas, audit every original 54-field block."""
    row = report["runs"]["labels"]
    before = start["column"]
    first_days, area = {}, {}
    for end in store.ENDS:
        data = phase_long.read(folder / "labels", row, "labels-" + str(end))
        meta = dict(before=(end - 1965) * 17520, after=(end - 1960) * 17520, first=end - 4)
        final = phase_long.restore(phase_long.read(folder / "labels", row, str(end)), meta["after"])
        first = phase_long.restore(phase_long.read(folder / "labels", row, "day1"), 48).column if end == 1965 else None
        check = blocks.check_block(data, before, final.column, first, start["seed"], meta)
        verify(check == row["blocks"][str(end)], "label closure")
        for i, y in enumerate(range(end - 4, end + 1)):
            key = str(y)
            first_days[key] = {k: v[i * 365].copy() for k, v in data.items()}
            area[key] = float(1.0 - data["veget"][365 * i + 364])
            verify(row["years"][key]["bare"] == area[key], "bare fraction")
        before = final.column
    return first_days, area


def growth(reference, candidate):
    """D6 year-end windows and direct year-on-year differences from each trajectory's own opening stocks."""
    ref, trial = (a[364::365, 2:4] for a in (reference, candidate))
    windows = expand_results.windows(ref, trial)
    increments = np.diff(trial, axis=0, prepend=np.zeros((1, 2))) - np.diff(ref, axis=0, prepend=np.zeros((1, 2)))
    return dict(
        windows={span: {key: v.tolist() for key, v in values.items()} for span, values in windows.items()},
        max_abs_increment=np.abs(increments).max(0).tolist(),
        increment_delta=increments.tolist(),
    )


def compare(folder, report, case, start, record, *, intervention_folders=None):
    """No alignment, tolerance adjustment, checkpoint substitution or day filtering."""
    if intervention_folders is not None:
        verify(
            record["arm"] != "base" and record["diagnostic"] and not record["training_ready"],
            "interventions cannot issue nominal products",
        )
        verify(set(intervention_folders) == set(map(str, store.YEARS)), "complete intervention")
    handoff, area = recheck_blocks(folder, report, start)
    row = report["runs"]["plain"]

    def load(key):
        return phase_long.read(folder / "plain", row, key)

    daily = load("daily")
    first = load("day1")
    step = load("step1")
    begin = phase_long.restore(first, 48)
    end = phase_long.restore(load("2010"), 876000)
    verify(row["audit"] == cold.audit("physical", daily, begin.column, end.column, row["amount"]), "closure reread")
    candidate = cold.ledger(daily, row["amount"])
    annual = record["annual"] = {}
    extra = record["phase_states"] = {}
    previous, stock, chunks = "-", 0.0, []
    for i, year in enumerate(store.YEARS):
        key = str(year)
        ref = case.paths["native"] / key if intervention_folders is None else intervention_folders[key]
        pin = case.ref["years"][key]
        info, days, jan, dec = pairs.native_year(ref, year, case.weather, pin, previous, stock)
        previous, stock = pin, days[-1, 6]
        chunks.append(days)

        def profile(name, digest, n):
            return profiles(pairs.checkpoint(ref, name, digest, i * 17520 + n, n - 1, info["njsc"]))

        if i == 0:
            fast = {k.removeprefix("fast."): v for k, v in step.items() if k.startswith("fast.")}
            snapshots = dict(step1=fast, day1=column_only(first))
            record["origin"] = pairs.origin(ref, info, case.weather, snapshots, jan)
            extra["step1"] = pairs.state_score(
                profile("step1", info["cold"]["first_half_hour_sha"], 1), phase_only(step)
            )

        fields = load(key)
        phase_long.restore(fields, 17520 * (i + 1))
        domain.phase_extent(
            daily["ledger.heat_min"][365 * i : 365 * (i + 1)], fields["column.fast.thermal.ptn"], fields["frozen"], year
        )
        dawn = load("jan-" + key)
        extra["jan-" + key] = pairs.state_score(profile("day1", info["first_sha"], 48), phase_only(dawn))
        extra[key] = pairs.state_score(profile("final", info["final"], 17520), phase_only(fields))
        ref_in = pairs.january(jan)
        x = pairs.state_score(ref_in, {k: handoff[key][k] for k in ref_in})
        projected, ae = pairs.projection(dec, audit.carried(column_only(fields)), area[key])
        y = pairs.state_score(dec, projected)
        part = candidate[i * 365 : (i + 1) * 365]
        np.testing.assert_allclose(audit.stocks(fields), part[-1, 2:4], rtol=0, atol=1e-8)
        score = audit.ten(days, part)
        annual[key] = dict(
            pin=pin,
            january=x,
            state=y,
            ae=ae,
            daily=score,
            native=days[-1, 2:4].tolist(),
            compact=part[-1, 2:4].tolist(),
            delta=(part[-1, 2:4] - days[-1, 2:4]).tolist(),
            passed=not (y["beyond"] or x["beyond"]) and score["passed"],
        )
    series = np.concatenate(chunks)
    np.testing.assert_array_equal(series[1:, 7], 0)
    np.testing.assert_allclose(series[0, 7], row["amount"], rtol=0, atol=1e-12)
    score = audit.ten(series, candidate)
    invalid = [int(y) for y, a in annual.items() if not a["passed"]]
    matched = bool(
        score["passed"] and not invalid and not any(record["origin"][k]["beyond"] for k in ("step1", "day1"))
    )
    record.update(
        daily=score,
        growth=growth(series, candidate),
        invalid_years=invalid,
        native_match=matched,
        passed=matched and record["trace_and_regression"],
        max_abs_year_end=np.abs((candidate - series)[364::365, 2:4]).max(0).tolist(),
        end_difference=(candidate[-1, 2:4] - series[-1, 2:4]).tolist(),
        native_carbon=hybrid_run.audit(series, 0.0),
        compact_carbon=hybrid_run.audit(candidate, 0.0),
        phase_beyond=sum(s["beyond"] for s in extra.values()),
        phase_max_abs={k: max(s["absolute"][k] for s in extra.values()) for k in ("liquid", "frozen")},
    )
    if intervention_folders is None and not case.rejection_pin():
        legacy = case.read("physical")
        old = pkg.read_npz(case.paths["physical"] / "daily.npz", legacy["files"]["daily"])
        baseline = cold.ledger(old, row["amount"])
        record["legacy"] = dict(
            pin=case.pins["physical"],
            delta=control.delta(old, daily),
            ten=audit.ten(baseline, candidate),
            reference=audit.ten(series, baseline),
            growth=growth(baseline, candidate),
        )
    return domain.Series("compact", case.identity, 1, 876000, candidate), series


def run(args, record):
    folder, report, case, start = station_run(args, record)
    compact, native = compare(folder, report, case, start, record)

    def candidate():
        if record["phase_beyond"]:
            raise domain.OutOfDomain(domain.Event("pair", "phase_state"))
        return compact, record

    def reference():
        ref = case.full()
        np.testing.assert_array_equal(ref.days, native)
        return ref

    selected, events = domain.route(case.identity, candidate, reference)
    record.update(selected=selected.engine, events=[asdict(e) for e in events])
    record["selection"] = store.saved(args.output / "selected.npz", dict(days=selected.days))
    print(case.site, record["daily"], record["invalid_years"], record["phase_beyond"], selected.engine, flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=scope.PANEL, candidate=True)
