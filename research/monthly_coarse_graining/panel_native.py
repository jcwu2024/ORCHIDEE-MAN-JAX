"""Return two frozen shared-inverse estimates to the original native PFT14 driver."""

import argparse
import json
import os
import pickle
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

from .delivery_capture import sha as bytes_sha
from .delivery_capture import verify

YEARS = tuple(range(1963, 1969))
CLOCK = 35040
BLOCK = 28
TRAINING_CONTROL = "021.0-111.0"
ARMS = ("mixed_lo", "mixed_hi")


def select_slots(roster):
    """The ordered admission roster alone determines the two return targets."""
    verify(roster["group"] == "test", "test roster required")
    rows = roster["rows"]
    verify(len({r["site"] for r in rows}) == len(rows), "duplicate sites")
    admitted = [r for r in rows if r["status"] == "admitted"]
    return [
        dict(slot=i + 1, row=admitted[i] if i < len(admitted) else None, arm=arm, tag=arm + "-noise0")
        for i, arm in enumerate(ARMS)
    ]


def target_result(record, slot):
    if slot["row"] is None:
        return None, "no admitted station for the fixed slot"
    entry = record["sites"].get(slot["row"]["site"], {})
    item = entry.get("results", {}).get(slot["tag"])
    if item is None:
        return None, entry.get("reason") or "missing inverse experiment"
    verify(item["status"] in ("ok", "failed"), "unknown inverse status")
    return (item, None) if item["status"] == "ok" else (None, item["reason"])


class Inputs(NamedTuple):
    bundle: Path
    manifest: dict
    weather: dict
    deck: bytes
    params: object
    arjv: float
    compact: object
    truth: object
    item: dict | None
    proof: dict | None
    contract: dict


def bundle_inputs(args, site, group, admission_sha):
    import numpy as np

    from .compact_audit import check_file, read_json, sha
    from .native_return import PHYSICS
    from .shared_data import SELECTION

    panel, root = args.panel, args.root
    bundle = panel / "bundles" / site
    case = panel / "cases" / site
    admission = read_json(panel / "receipts" / f"{site}.json", admission_sha)
    verify(
        admission["site"] == site
        and admission["group"] == group
        and admission["selection_sha256"] == SELECTION
        and admission["status"] == "admitted"
        and Path(admission["bundle"]).resolve() == bundle.resolve()
        and Path(admission["case"]).resolve() == case.resolve(),
        "native panel admission",
    )
    bundle_sha = admission["bundle_sha256"]
    manifest = read_json(bundle / "manifest.json", bundle_sha)
    sealed = read_json(panel / "bundle-receipts" / f"{site}.json", admission["bundle_receipt_sha256"])
    meta = read_json(case / "case.json", admission["case_sha256"])
    verify(
        manifest == meta["bundle"]
        and meta["native_manifest"] == bundle_sha == sealed["manifest_sha256"]
        and sealed["site"] == site
        and sealed["group"] == group
        and sealed["selection"] == SELECTION
        and sealed["status"] == "admitted"
        and sealed["history"] == manifest["history"] == admission["historical"],
        "native bundle lineage",
    )
    start = manifest["start"]
    verify(
        manifest["format"] == 1
        and manifest["physics"] == PHYSICS
        and manifest["mode"] == manifest["name"] == "control"
        and "weights" not in manifest
        and manifest["site_code"] == start["site"] == site
        and manifest["panel_selection"] == SELECTION
        and start["year"] == YEARS[0]
        and start["initial_clock"] == CLOCK,
        "original native bundle",
    )
    params = np.asarray(start["parameter_readback"])
    verify(params.shape == (4,) and np.isfinite(params).all() and np.all(params > 0), "native parameters")
    np.testing.assert_array_equal(params, sealed["parameters"])
    np.testing.assert_array_equal(params, admission["checks"]["parameters"])
    arjv = sealed["arjv"]
    verify(np.isfinite(arjv) and arjv == admission["checks"]["arjv"] == meta["checks"]["arjv"], "original ARJV")
    history = manifest["history"]
    check_file(Path(history["original_deck_path"]), history["original_deck_sha256"])
    check_file(bundle / "start.pkl", start["checkpoint_sha256"])
    deck = check_file(bundle / "used_run.def", manifest["deck"]).read_bytes()
    check_file(case / "used_run.def", manifest["deck"])
    check_file(root / "configs/orchidee_man_250919.yaml", manifest["config"])
    verify(meta["initial"] == admission["initial_sha256"] and meta["weather"] == admission["weather_sha256"], "case")
    check_file(case / "initial.npz", meta["initial"])
    weather = read_json(case / "weather/run.json", meta["weather"])
    forcing = read_json(panel / "receipts/forcing.json", admission["forcing_receipt_sha256"])
    verify(
        weather["format"] == 1
        and weather["inputs"] == {k: manifest[k] for k in ("physics", "deck", "config", "start")}
        and weather["counts"] == [365] * 6
        and weather["years"] == admission["years"]
        and weather["forcing"] == admission["atmosphere_sha256"]
        and weather["checks"]["arjv"] == arjv
        and manifest["config"] == forcing["config"]["sha256"]
        and start["forcing_sha256"] == weather["years"][0]["forcing_sha256"],
        "original weather contract",
    )
    check_file(case / "weather/atmosphere.npz", weather["forcing"])
    for i, (year, annual) in enumerate(zip(YEARS, weather["years"], strict=True)):
        verify(
            annual["year"] == year
            and annual["days"] == 365
            and annual["first"] == CLOCK + 1 + i * 365 * 48
            and annual["last"] == CLOCK + (i + 1) * 365 * 48
            and annual["forcing_sha256"] == forcing["years"][str(year)]["sha256"]
            and Path(annual["forcing_path"]).resolve() == (root / f"data/forcing/cruncep_twodeg_{year}.nc").resolve(),
            "annual weather provenance",
        )
    verify(sha(bundle / "manifest.json") == bundle_sha, "bundle changed during verification")
    return bundle, manifest, weather, deck, params, arjv, admission


def formal_inputs(args, record, inverse_contract, report, adapter, slot, item):
    import numpy as np

    from .compact_audit import sha
    from .fast_deck import patch_deck
    from .native_return import PARAMS
    from .shared_transfer import case_and_labels, evaluate, read_daily, reference

    row = slot["row"]
    site, arm, tag = row["site"], slot["arm"], slot["tag"]
    bundle, manifest, weather, deck, base, arjv, admission = bundle_inputs(args, site, "test", row["case_receipt"])
    entry = record["sites"][site]
    inputs = case_and_labels(args.root, args.panel, row, entry, record)
    np.testing.assert_array_equal(inputs[4], base)
    baseline = reference(inputs, "base", entry["base_reference"])
    truth = reference(inputs, arm, item["reference"])
    compact = read_daily(args.run / site / f"{tag}.npz", item["archive"], inputs[3], replay=True)
    proof = evaluate(
        entry, item, arm, 0.0, inverse_contract["seed"], base, baseline, truth, compact, inverse_contract["limit"]
    )
    params = np.asarray(item["physical_parameters"])
    deck = patch_deck(deck, dict(zip(PARAMS, params, strict=True)))
    provenance = dict(
        site=site,
        group="test",
        slot=slot,
        inverse=report,
        inverse_path=str(args.run.resolve()),
        inverse_adapter=adapter,
        candidate=inverse_contract["candidate"],
        freeze=inverse_contract["freeze"],
        label=inputs[2],
        archive=item["archive"],
        target=item["reference"],
        multipliers=proof["q"],
        baseline=base.tolist(),
        admission=row["case_receipt"],
        weather=admission["weather_sha256"],
        bundle=sha(bundle / "manifest.json"),
    )
    return Inputs(bundle, manifest, weather, deck, params, arjv, compact, truth, item, proof, provenance)


def control_inputs(args):
    import numpy as np

    from . import compact_package as package
    from . import panel_labels
    from .compact_audit import read_json, sha
    from .fit_water import scripts
    from .native_return import PARAMS
    from .shared_data import SELECTION, group_sites
    from .shared_transfer import read_daily

    site = TRAINING_CONTROL
    verify(site in group_sites(args.panel, "train"), "fixed training control")
    verify(panel_labels.terminal(args.panel, site, "train", SELECTION), "training label terminal")
    label_path = args.panel / "label-receipts" / f"{site}.json"
    label_sha = sha(label_path)
    label = read_json(label_path, label_sha)
    verify(label["status"] == "admitted", "training control admitted")
    admission_sha = label["case_receipt_sha256"]
    bundle, manifest, weather, deck, base, arjv, admission = bundle_inputs(args, site, "train", admission_sha)
    folder = args.panel / "labels" / site
    label_meta = read_json(folder / "run.json", label["run_sha256"])
    verify(
        label_meta["format"] == 1
        and label_meta["days"] == 2190
        and label_meta["origin"]
        == dict(
            case=admission["case_sha256"],
            initial=admission["initial_sha256"],
            weather=admission["weather_sha256"],
            forcing=weather["forcing"],
            bundle=manifest,
            mode="control",
        )
        and label_meta["panel"]
        == dict(selection=SELECTION, group="train", admission=admission_sha, arms=list(panel_labels.plan("train")))
        and tuple(label_meta["parameter_axes"]) == PARAMS
        and label_meta["source"] == scripts(package.SOURCES + ("compact_run",))
        and label_meta["script"] == scripts(("daily_labels",))
        and label_meta["caller"] == scripts(("panel_labels",)),
        "training base label lineage",
    )
    reference = label_meta["arms"]["base"]
    verify(reference["sha"] == label["arms"]["base"], "training base digest")
    np.testing.assert_array_equal(reference["parameters"], base)
    np.testing.assert_array_equal(reference["multipliers"], np.ones(4))
    daily = read_daily(folder / "base.npz", reference["sha"], CLOCK + 48 * np.arange(1, args.control_days + 1))
    provenance = dict(
        site=site,
        group="train",
        label=label["run_sha256"],
        label_receipt=label_sha,
        archive=reference["sha"],
        admission=admission_sha,
        weather=admission["weather_sha256"],
        bundle=sha(bundle / "manifest.json"),
        control_days=args.control_days,
    )
    return Inputs(bundle, manifest, weather, deck, base, arjv, daily, daily, None, None, provenance)


def checked_year(folder, digest, contract, year, previous):
    """Verify an annual artifact and its entire predecessor linkage before reuse."""
    import numpy as np

    from .compact_audit import check_file, read_json
    from .hybrid_run import FIELDS, audit
    from .native_return import PARAMS

    receipt = read_json(folder / "year.json", digest)
    start_clock = CLOCK + (year - YEARS[0]) * 365 * 48
    verify(
        receipt["contract"] == contract
        and receipt["year"] == year
        and receipt["days"] == 365
        and receipt["initial_clock"] == start_clock
        and receipt["last_clock"] == start_clock + 365 * 48
        and receipt["previous_sha256"] == previous["restart_sha256"]
        and ("last_state" not in previous or receipt["start_state"] == previous["last_state"]),
        "annual restart chain",
    )
    for phase in ("before_first_day", "after_first_day", "later_parameters"):
        actual = receipt[phase]
        np.testing.assert_array_equal([actual[p] for p in PARAMS], contract["params"])
        verify(actual["ARJV"] == contract["arjv"], "annual effective ARJV")
    check_file(folder / "final.pkl", receipt["restart_sha256"])
    check_file(folder / "used_run.def", contract["deck"])
    ledger = check_file(folder / "days.jsonl", receipt["daily_sha256"])
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf8").splitlines()]
    np.testing.assert_array_equal([r["day"] for r in rows], np.arange(1, 366))
    np.testing.assert_array_equal([r["clock"] for r in rows], start_clock + 48 * np.arange(1, 366))
    data = np.array([[r[k] for k in FIELDS] for r in rows])
    verified = audit(data, receipt["previous_carbon"])
    verify(all(receipt[k] == v for k, v in verified.items()), "annual carbon ledger readback")
    if "endpoint" in previous:
        verify(abs(receipt["previous_carbon"] - previous["endpoint"]["biomass"]) < 1e-8, "annual live-carbon handoff")
    return receipt, data


def simulate(args, folder, inputs, contract, state, clock, predecessor, days):
    import jax
    import numpy as np

    from jax_orchidee.driver import orchestration as driver

    from .compact_audit import sha
    from .delivery_capture import digest_state, prepare, row_for, transition
    from .fit_horizon import write
    from .hybrid_run import FIELDS, audit, later, schedule, source_year
    from .native_return import compare_daily, effective

    t, c = perf_counter(), process_time()
    year = args.year
    folder.mkdir(exist_ok=False)
    verify(not driver.driver_year_handoff_state_gaps(state), "incoming annual handoff")
    start = dict(inputs.manifest["start"], year=year, parameter_readback=inputs.params.tolist())
    cfg, ctx, checks = prepare(args.root, folder, start, inputs.deck, 1.0)
    info = dict(
        contract=contract,
        year=year,
        days=days,
        initial_clock=clock,
        previous_sha256=predecessor,
        start_state=digest_state(state),
        **checks,
        before_first_day=effective(ctx, inputs.params, inputs.arjv),
    )
    verify(info["deck_sha256"] == sha(folder / "used_run.def") == contract["deck"], "patched deck readback")
    result = transition(cfg, ctx, state, year, 1)
    verify(result.ready_for_day_end_state, "ordinary first day")
    jax.block_until_ready(result.day_end_state.fields_by_component)
    row = row_for(1, result, state)
    verify(row["clock"] == clock + 48, "first clock")
    state, ctx = result.day_end_state, result.prepared_context
    info.update(
        first_state=row["state_sha256"],
        first_day=row,
        previous_carbon=row["previous_carbon"],
        after_first_day=effective(ctx, inputs.params, inputs.arjv),
        later_parameters=effective(ctx, inputs.params, inputs.arjv),
    )
    info.update(source_year(args.root, ctx, year, clock))
    annual = inputs.weather["years"][year - YEARS[0]]
    verify(Path(info["forcing_path"]).resolve() == Path(annual["forcing_path"]).resolve(), "original forcing path")
    for key in ("forcing_sha256", "co2", "first_forcing"):
        verify(info[key] == annual[key], ("original annual forcing", key))
    write(folder / "first_day.json", info)
    rows = [[row[k] for k in FIELDS]]
    state, extra = later(cfg, ctx, state, year, schedule([days], BLOCK)[0], None, None, info)
    rows.extend(extra)
    verify(len(rows) == days and int(state.tstep) == 48 * days - 1, "annual local endpoint")
    last = int(state.source_clock_runtime.last_applied_istp)
    verify(last == clock + 48 * days and not driver.driver_year_handoff_state_gaps(state), "annual global endpoint")
    data = np.asarray(rows)
    info.update(audit(data, info["previous_carbon"]))
    ledger = folder / "days.jsonl"
    with ledger.open("x", encoding="utf8") as log:
        for i, values in enumerate(data, 1):
            print(
                json.dumps(
                    dict(day=i, clock=clock + 48 * i, **dict(zip(FIELDS, map(float, values), strict=True))),
                    allow_nan=False,
                ),
                file=log,
            )
    restart = folder / "final.pkl"
    restart.write_bytes(pickle.dumps(state, protocol=5))
    offset = (year - YEARS[0]) * 365
    info.update(
        last_clock=last,
        last_state=digest_state(state),
        restart_sha256=sha(restart),
        daily_sha256=sha(ledger),
        compact_comparison=compare_daily(inputs.compact[offset : offset + days], data[:, :6], year, clock),
        truth_comparison=compare_daily(inputs.truth[offset : offset + days], data[:, :6], year, clock),
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
    )
    write(folder / "year.json", info)
    return info, data


def final_comparison(inputs, observations):
    import numpy as np

    from .daily_inverse import normalize
    from .native_return import compare_daily
    from .shared_transfer import DAYS, objective, physical, project

    item = inputs.item
    clean = project(inputs.truth[:DAYS])
    native = physical(observations, inputs.truth, clean, normalize(clean))
    noisy, _ = objective(observations, np.asarray(item["observations"]), np.asarray(item["sigma"]))
    compact = inputs.proof["fitted"]
    return dict(
        days=len(observations),
        native=native,
        compact=compact,
        baseline=inputs.proof["baseline"],
        objective_delta=native["objective"] - compact["objective"],
        native_noisy_cost=noisy,
        compact_noisy_cost=inputs.proof["fitted_noisy_cost"],
        observation_comparison=compare_daily(inputs.compact, observations, YEARS[0], CLOCK),
    )


def run(args):
    from .paired_cost import pin

    pin(args.cpu)
    from .compact_audit import read_json, sha
    from .fit_horizon import write
    from .fit_water import identity, scripts
    from .hybrid_run import SOURCES, read_start
    from .memory_inputs import runtime
    from .shared_transfer import contract_for

    t, c = perf_counter(), process_time()
    if args.control:
        dest = args.output
        inputs = control_inputs(args)
    else:
        verify(read_json(args.run / "run.json")["contract"]["group"] == "test", "test inverse required")
        record, inverse_contract, root, report, adapter = contract_for(args)
        verify(root.resolve() == args.root.resolve() and inverse_contract["group"] == "test", "frozen test inverse")
        frozen = read_json(args.freeze, inverse_contract["freeze"])
        verify(
            frozen["names"][0] == frozen["decision"]["winner"]
            and frozen["authorized"][0] == inverse_contract["candidate"],
            "main frozen candidate",
        )
        slot = select_slots(inverse_contract["roster"])[args.slot - 1]
        dest = args.output / f"slot-{args.slot}"
        item, reason = target_result(record, slot)
        if item is None:
            verify(args.year == YEARS[0], "missing target has no continuation")
            dest.mkdir(parents=True, exist_ok=False)
            write(
                dest / "run.json",
                dict(
                    slot=slot,
                    inverse=report,
                    freeze=inverse_contract["freeze"],
                    status="failed",
                    complete=False,
                    reason=reason,
                    years={},
                ),
            )
            return
        try:
            inputs = formal_inputs(args, record, inverse_contract, report, adapter, slot, item)
        except Exception as exc:
            if args.year == YEARS[0]:
                dest.mkdir(parents=True, exist_ok=False)
                write(
                    dest / "run.json",
                    dict(
                        slot=slot,
                        inverse=report,
                        freeze=inverse_contract["freeze"],
                        status="failed",
                        complete=False,
                        reason=f"{type(exc).__name__}: {exc}",
                        years={},
                    ),
                )
            raise
        verify(sha(args.run / "run.json") == report, "inverse changed during verification")

    proc, runtime_ident = runtime(args)
    current = identity(args)
    verify(
        current["physics"] == inputs.manifest["physics"]
        and runtime_ident["source_sha256"] == inputs.manifest["package"],
        "native runtime identity",
    )
    source = scripts(tuple(dict.fromkeys((*SOURCES, "panel_native", "native_return", "fast_deck", "shared_transfer"))))
    contract = dict(
        **inputs.contract,
        physics=current["physics"],
        package=inputs.manifest["package"],
        params=inputs.params.tolist(),
        arjv=inputs.arjv,
        deck=bytes_sha(inputs.deck),
        block=BLOCK,
        scripts=source,
        control=args.control,
    )
    file = dest / "run.json"
    history = []
    previous = dict(restart_sha256=inputs.manifest["start"]["checkpoint_sha256"])
    if args.year == YEARS[0]:
        dest.mkdir(exist_ok=False, parents=True)
        info = dict(
            contract=contract,
            manifest=inputs.manifest,
            runtime=runtime_ident,
            proof=inputs.proof,
            years={},
            annual_processes=[],
            complete=False,
            status="running",
        )
        resume = None
    else:
        info = read_json(file)
        verify(
            info["contract"] == contract
            and info["manifest"] == inputs.manifest
            and info["runtime"] == runtime_ident
            and info["status"] == "running"
            and not info["complete"],
            "annual continuation contract",
        )
        expected = YEARS[: YEARS.index(args.year)]
        verify(list(info["years"]) == [str(y) for y in expected], "consecutive annual receipts")
        verify(len(info["annual_processes"]) == len(expected), "annual process records")
        for year, process_record in zip(expected, info["annual_processes"], strict=True):
            verify(
                process_record["year"] == year and process_record["receipt"] == info["years"][str(year)],
                "annual process receipt",
            )
            previous, data = checked_year(dest / str(year), info["years"][str(year)], contract, year, previous)
            history.append(data[:, :6])
        resume = dest / str(expected[-1])
    days = args.control_days if args.control else 365
    process = dict(**current, runtime=runtime_ident, year=args.year, pid=os.getpid(), cache=str(args.cache.resolve()))
    process["environment"] = {
        k: os.getenv(k)
        for k in ("PJRT_NPROC", "XLA_FLAGS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    info["annual_processes"].append(process)
    write(file, info)
    try:
        state, year, clock, predecessor = read_start(inputs.bundle, inputs.manifest, resume, contract)
        verify(year == args.year and predecessor == previous["restart_sha256"], "annual predecessor")
        receipt, data = simulate(args, dest / str(year), inputs, contract, state, clock, predecessor, days)
        year_sha = sha(dest / str(year) / "year.json")
        info["years"][str(year)] = year_sha
        if args.control:
            verify(receipt["compact_comparison"]["pass_gate"], "unchanged native baseline control")
        else:
            checked, audited = checked_year(dest / str(year), year_sha, contract, year, previous)
            verify(checked == receipt, "annual receipt readback")
            history.append(audited[:, :6])
            if year == YEARS[-1]:
                import numpy as np

                info["comparison"] = final_comparison(inputs, np.concatenate(history))
        process["receipt"] = year_sha
        info["complete"] = args.control or year == YEARS[-1]
        info["status"] = "complete" if info["complete"] else "running"
    except Exception as exc:
        info.update(status="failed", reason=f"{type(exc).__name__}: {exc}", failed_year=args.year)
        raise
    finally:
        memory = proc.memory_info()
        process.update(
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
            peak_mib=getattr(memory, "peak_wset", memory.rss) / 2**20,
        )
        info.update(
            cpu_s=sum(p["cpu_s"] for p in info["annual_processes"]),
            wall_s=sum(p["wall_s"] for p in info["annual_processes"]),
            peak_mib=max(p["peak_mib"] for p in info["annual_processes"]),
        )
        write(file, info)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "cache", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("run", "freeze"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--slot", type=int, choices=(1, 2))
    p.add_argument("--year", required=True, type=int, choices=YEARS)
    p.add_argument("--cpu", required=True, type=int)
    p.add_argument("--control", action="store_true")
    p.add_argument("--control-days", type=int, choices=(7, 365), default=7)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.control:
        if args.run is not None or args.freeze is not None or args.slot is not None or args.year != YEARS[0]:
            p.error("control uses only the fixed training station and 1963")
    elif args.run is None or args.freeze is None or args.slot is None:
        p.error("formal return requires --run, --freeze and --slot")
    run(args)


if __name__ == "__main__":
    main()
