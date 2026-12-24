"""Produce and read the D4 original-parameter cold physical development cases."""

import argparse
import json
import os
import subprocess
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_cold_audit as audit
from . import bridge_cold_native as native
from . import bridge_cold_run as physical
from . import bridge_scale_dev_teacher as history
from . import compact_package as pkg
from . import compact_run, hybrid_run, native_return
from . import teacher50_source as weather
from . import teacher50_store as store
from . import teacher_bulk_inputs as bulk_inputs
from . import teacher_bulk_report as bulk_report
from .bridge_origin_data import Case
from .delivery_capture import prepare, sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .teacher50_inventory import PAPER

ORDER = history.ORIGINAL_ORDER
OUT = native.BASE / "growth_a9103e80/dev"
PROTOCOL = Path(__file__).with_name("GROWTH_DEV_PROTOCOL.md")
P3 = "8cdb9e43258d914e7afc9df420ffb1f7e1f19a0c5f6e75c1f8599f9bf823fa09"
DAYS = 50 * 365


def contract():
    return dict(protocol=sha(PROTOCOL.read_bytes()), partition=history.SELECTION, training_release=P3)


def source_stamp():
    return {
        **physical.sources(),
        **scripts(("bridge_cold_audit", "bridge_scale_dev_teacher", "teacher50_source", "growth_dev")),
    }


def source_scope(root):
    """Check only the sealed original partition and training metadata."""
    history.source_scope(root)
    release = bulk_report.read(root, "P3", P3)
    candidates = {r["site"] for r in release["sites"]}
    admitted = {r["site"] for r in release["sites"] if r["base"]}
    verify(len(candidates) == 84 and len(admitted) == 78 and candidates.isdisjoint(ORDER), "P3 overlap")


def paper(root, site, old):
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference
    from jax_orchidee.driver.run_def_materialization import materialize_case_run_def_values, read_run_def_values

    verify(site in ORDER and old["site"] == site and old["group"] == "validation", "development station only")
    ref = resolve_paper_landpoint_reference(root, site)
    verify(
        ref.layout == "raw_server_copy" and ref.output_dir.resolve().is_relative_to((root / PAPER / site).resolve()),
        "resolved paper station",
    )
    values = materialize_case_run_def_values(
        base_used_run_def=ref.used_run_def, case_run_def=ref.run_def, base_is_fortran_used_truth=True
    )
    restart = {k: values[k] for k in native.NATIVE}
    verify(set(restart.values()) == {"NONE"} and float(values["TIME_SKIP"]) == 0, "paper cold run")
    verify(values["IMPOSE_VEG"] == "y", "paper imposed vegetation")
    originals = read_run_def_values(ref.run_def)
    names = [k + "__00014" for k in native.NAMES]
    params = [float(values[k]) for k in names]
    np.testing.assert_allclose(params, [float(originals[k]) for k in names], rtol=0, atol=1e-13)
    deck = "".join(f"{k} = {values[k]}\n" for k in sorted(values)).encode()
    proof = dict(
        site=site,
        year=1961,
        parameter_readback=params[:4],
        arjv=params[4],
        original=str(ref.run_def.relative_to(root)),
        original_sha=sha(ref.run_def.read_bytes()),
        used=str(ref.used_run_def.relative_to(root)),
        used_sha=sha(ref.used_run_def.read_bytes()),
        deck=sha(deck),
        config=sha((root / "configs/orchidee_man_250919.yaml").read_bytes()),
        compared_keys=len(values),
        restart=restart,
    )
    if old["original_status"] == "admitted":
        archived = history.read_json(root / history.PANEL / "cases" / site / "case.json", old["case"])["bundle"]
        np.testing.assert_array_equal(archived["start"]["parameter_readback"], params[:4])
        verify(archived["history"]["original_deck_sha256"] == proof["original_sha"], "same paper station deck")
    return proof, deck


def check_start(start, proof):
    verify(set(start) == {"site", "column", "seed", "params"} and int(start["column"].clock) == 0, "origin")
    verify(start["seed"].shape == (21,) and float(start["seed"][:12].sum()) > 0, "first-day seed carbon")
    np.testing.assert_array_equal(start["column"].plant.carbon, 0)
    np.testing.assert_array_equal(start["params"], proof["parameter_readback"])
    np.testing.assert_array_equal(start["site"].arjv, proof["arjv"])


def native_day(config, context, folder, record):
    import jax

    result, trace = native.first_day(config, context, folder)
    state = result.day_end_state
    jax.block_until_ready(state.fields_by_component)
    verify(int(state.source_clock_runtime.last_applied_istp) == 48 and int(state.tstep) == 47, "native first-day clock")
    verify(
        trace["mode"] == "cold_start_no_restart"
        and trace["first_istp"] == 1
        and trace["initial_carbon"] == trace["pre_main_lai"] == 0
        and trace["pre_main_veget"] == 1,
        "native first-half-hour entry",
    )
    p = record["paper"]
    after = native_return.effective(result.prepared_context, p["parameter_readback"], p["arjv"])
    verify(after == record["effective"], "native effective parameters")
    values = np.asarray(hybrid_run.daily(result))[None]
    carry = audit.packet_fields(state)
    record["native"] = dict(
        trace=trace,
        effective=after,
        fields=hybrid_run.FIELDS,
        ledger=values.tolist(),
        audit=hybrid_run.audit(values, 0.0),
        carry=store.saved(folder / "day1.npz", carry),
    )
    return values, carry, result.prepared_context


def work(args, folder, record):
    import jax

    from jax_orchidee.driver import orchestration as d

    from . import bridge_cold_column

    source_scope(args.root)
    site = args.site
    old = history.source_row(args.root, site, history.ORDER.index(site) + 1)
    record["history"] = old
    record["phase"] = "initial"
    proof, deck = paper(args.root, site, old)
    record["paper"] = proof
    input_folder = folder / "input"
    input_folder.mkdir()
    config, context, record["checks"] = prepare(args.root, input_folder, proof, deck, 1.0)
    ctx = d._paper_native_initialization_context(context, year=1961)
    verify(not ctx.first_step_bundle.missing_static_fields, "incomplete static fields")
    record["effective"] = native_return.effective(ctx, proof["parameter_readback"], proof["arjv"])
    start, payload = bridge_cold_column.initialize(ctx, proof)
    check_start(start, proof)
    flat = pkg.flatten(start)
    verify(len(flat) == 136, "cold initial field schema")
    record.update(
        initial=store.saved(input_folder / "initial.npz", flat),
        initial_clock=0,
        start_year=1961,
        date0=float(d._source_clock_setup(ctx).runtime.binding.date0),
        forcing_indices=ctx.first_step_bundle.domain.forcing_indices_zero_based.tolist(),
        seed_gC=float(start["seed"][:12].sum()),
        phase="weather",
    )
    files, record["weather_sources"] = bulk_inputs.checked_files(args.root)
    before = perf_counter(), process_time()
    head, meta, tail, years = weather.fresh(args.root, ctx, payload)
    years = meta + years
    verify(len(years) == len(store.YEARS), "all annual weather sources")
    verify(all(y["forcing_sha256"] == files[str(y["year"])]["sha256"] for y in years), "weather source bytes")
    record["years"] = years
    data = weather.join((head, tail))
    del head, tail
    days = weather.check_weather(data, years, start)
    record.update(atmosphere=store.saved(input_folder / "atmosphere.npz", data), weather=store.elapsed(before))
    del data

    record["phase"] = "native_day1"
    native_folder = folder / "native"
    native_folder.mkdir()
    before = perf_counter(), process_time()
    native_values, carry, native_context = native_day(config, context, native_folder, record)
    fs = hybrid_run.source_year(args.root, native_context, 1961, 0)
    verify(all(years[0][k] == v for k, v in fs.items()), "native first-day atmosphere")
    record["native"].update(weather=fs, **store.elapsed(before))
    del ctx, context, native_context, payload

    record.update(phase="physical", calls=[], builds={}, files={})
    path = folder / "physical"
    path.mkdir()
    physical.simulate(*jax.device_put((start, days)), "physical", (), record, path)
    record["phase"] = "pair_day1"
    z = pkg.read_npz(path / "daily.npz", record["files"]["daily"])
    full = pkg.read_npz(path / "day1.npz", record["files"]["day1"])
    record["ten"] = audit.ten(native_values, physical.ledger(z, record["seed_gC"])[:1])
    record["end"] = audit.fields_match(carry, audit.carried(full))
    verify(
        record["ten"]["passed"] and record["end"]["fields"] == 44 and not record["end"]["beyond"], "native first day"
    )
    np.testing.assert_array_equal(z["clock"], days.end_clock)


def run(args):
    verify(args.site in ORDER and args.output.resolve() == (args.root / OUT).resolve(), "development output scope")
    verify(status(args.output, args.site)["status"] != "ok", "an accepted trajectory already exists")
    folder = args.output / args.site / f"attempt-{args.attempt:02d}"
    folder.mkdir(parents=True, exist_ok=False)
    before = perf_counter(), process_time()
    record = dict(site=args.site, phase="runtime", contract=contract())
    proc = None
    try:
        proc, ident = runtime(args)
        record.update(
            identity(args), runtime=ident, source=source_stamp(), env={k: os.getenv(k) for k in compact_run.ENV}
        )
        verify(record["physics"] == native.PHYSICS and ident["source_sha256"] == store.PACKAGE, "physical delivery")
        verify(Path(record["module"]).resolve().parents[1] == PROTOCOL.resolve().parents[2], "research checkout")
        subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
        write(folder / "inputs.json", record)
        record["phase"] = "source_scope"
        work(args, folder, record)
        verify(record["contract"] == contract() and record["source"] == source_stamp(), "changed code or protocol")
        record.update(phase="complete", peak_mib=proc.memory_info().peak_wset / 2**20, **store.elapsed(before))
        digest = store.seal(folder, record)
        print("complete", args.site, digest, record["wall_s"], record["peak_mib"], flush=True)
    except Exception as error:
        record.update(
            **store.elapsed(before), reason=str(error), error_type=type(error).__name__, trace=traceback.format_exc()
        )
        if proc is not None:
            record["peak_mib"] = proc.memory_info().peak_wset / 2**20
        write(folder / "failure.json", record)
        raise


def _attempt(output_root, site):
    verify(site in ORDER, "outside the fixed development roster")
    attempts = sorted((Path(output_root) / site).glob("attempt-[0-9][0-9]"))
    if not attempts:
        return None
    successful = [p for p in attempts if (p / "complete.json").is_file()]
    verify(len(successful) <= 1, "multiple accepted attempts")
    return successful[0] if successful else attempts[-1]


def status(output_root, site):
    """Inspect only receipt metadata for one of the original eight development sites."""
    folder = _attempt(output_root, site)
    if folder is None:
        return dict(site=site, status="pending", phase="unstarted")
    if (folder / "complete.json").is_file():
        r, pin = store.sealed(folder)
        verify(r["site"] == site and r["phase"] == "complete", "development receipt")
        return dict(
            site=site, status="ok", phase=r["phase"], report=pin, history=r["history"], last_integrated_clock=48 * DAYS
        )
    fail = folder / "failure.json"
    if not fail.is_file():
        return dict(site=site, status="pending", phase="unsealed", attempt=folder.name)
    r = json.loads(fail.read_bytes())
    verify(r["site"] == site, "development failure receipt")
    calls = r.get("calls", ())
    return dict(
        site=site,
        status="failed",
        phase=r["phase"],
        attempt=folder.name,
        reason=r["reason"],
        error_type=r["error_type"],
        history=r.get("history"),
        last_integrated_clock=calls[-1]["clock"] if calls else None,
        report=sha(fail.read_bytes()),
    )


def load(output_root, site):
    """Return the checked same-input Case and the accepted daily physical arrays."""
    folder = _attempt(output_root, site)
    verify(folder is not None, "no development trajectory")
    r, _ = store.sealed(folder)
    verify(
        r["site"] == r["paper"]["site"] == site
        and r["phase"] == "complete"
        and r["contract"] == contract()
        and r["source"] == source_stamp()
        and r["physics"] == native.PHYSICS
        and r["ten"]["passed"]
        and r["end"]["fields"] == 44
        and not r["end"]["beyond"]
        and r["audit"]["last_clock"] == 48 * DAYS,
        "unaccepted development trajectory",
    )
    path = folder / "input"
    start = pkg.rebuild(pkg.read_npz(path / "initial.npz", r["initial"]))
    check_start(start, r["paper"])
    data = pkg.read_npz(path / "atmosphere.npz", r["atmosphere"])
    days = weather.check_weather(data, r["years"], start)
    z = pkg.read_npz(folder / "physical/daily.npz", r["files"]["daily"])
    np.testing.assert_array_equal(z["clock"], days.end_clock)
    verify(z["obs"].shape == (DAYS, 6) and np.isfinite(z["obs"]).all(), "daily physical observations")
    return Case(**start, days=days), z


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, choices=(8, 10), required=True)
    p.add_argument("--site", choices=ORDER, required=True)
    p.add_argument("--attempt", type=int, default=1, choices=range(1, 100), metavar="1..99")
    run(p.parse_args())
