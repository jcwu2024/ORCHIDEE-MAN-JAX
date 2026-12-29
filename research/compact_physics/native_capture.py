"""Full JAX observation experiment. One pilot and one source clock per process.

Run a readout with a byte-preserving restart, then a plain integration
from the same native boundary. Hooks are private to this CPU process
and return the original result.
"""

import gc
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np

from jax_orchidee.driver import orchestration as d
from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import hybrid_block, hybrid_check, hybrid_run, native_return
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import SLOW, digest_state, verify

from . import experiment, phase_window, sand_native
from .evidence import audit


def first_packet_digest(packet):
    """Include all four STOMATE and five daily accumulator provenance strings."""
    expected = {
        f"['{SLOW}']{part}['provenance'][{i}]" for part, n in (("", 4), ("['daily_accumulators']", 5)) for i in range(n)
    }
    provenance = []

    def encode(path, value):
        if isinstance(value, str):
            key = jax.tree_util.keystr(path)
            provenance.append(key)
            return np.frombuffer(value.encode("utf-8"), dtype=np.uint8)
        return value

    encoded = jax.tree_util.tree_map_with_path(encode, packet.fields_by_component)
    verify(set(provenance) == expected, "cold provenance schema")
    return digest_state(SimpleNamespace(fields_by_component=encoded))


def packet_control(actual, ref):
    """Compare all numeric state bytes. digest_state also checks the two bare-slot NaNs."""
    verify(
        actual.tstep == ref.tstep
        and int(actual.source_clock_runtime.last_applied_istp) == int(ref.source_clock_runtime.last_applied_istp)
        and actual.source_clock_runtime.binding == ref.source_clock_runtime.binding,
        "driver clock or binding",
    )
    digest = first_packet_digest if int(ref.tstep) == 0 else digest_state
    left, right = digest(actual), digest(ref)
    return dict(actual=left, reference=right, identical=left == right)


def origin(root, case, record):
    """The cold scaffold already collects 48 STOMATE inputs. Keep each parallel SECHIBA outlet."""
    folder = case.paths["native"] / "1961"
    row = json.loads(audit.checked(folder / "year.json", case.ref["years"]["1961"]))
    verify(audit.checked(folder / "used_run.def", case.weather["paper"]["deck"]) == case.deck, "cold deck")
    cfg = root / "configs/orchidee_man_250919.yaml"
    ctx = d.prepare_paper_1961_driver_context(
        cfg,
        year=1961,
        used_run_def_path=folder / "used_run.def",
        reference_run_dir=resolve_paper_landpoint_reference(root, case.site).output_dir,
    )
    verify(native_return.effective(ctx, row["parameters"], row["arjv"]) == row["before"] == row["after"], "nominal arm")
    first, packets, out, daily = cold_observation(cfg, ctx)
    pp = first.first_step_coverage.initialized_payloads["diffuco_first_step_precall"].payload
    info = record["origin"] = {}
    reference = pairs.checkpoint(folder, "step1", row["cold"]["first_half_hour_sha"], 1, 0, row["njsc"])
    info["step1"] = packet_control(packets[0], reference)
    day1 = pairs.checkpoint(folder, "day1", row["first_sha"], 48, 47, row["njsc"])
    info["day1"] = packet_control(first.first_day_end_state, day1)
    info["binding"] = row["first_sha"]
    info["first_payload_keys"] = sorted(pp)
    info["daily"] = daily.tolist()
    return cfg, first.prepared_context, first.first_day_end_state, row, out, daily


def cold_observation(cfg, ctx):
    """Read 48 native outlets without requiring an already archived reference year."""
    packets = []
    name = "driver_previous_step_state_from_next_step_hydrol_scaffold"
    step = getattr(d, name)

    def observed(*args, **kwargs):
        result = step(*args, **kwargs)
        packets.append(result)
        return result

    with patch.object(d, name, observed):
        first = d.paper_1961_driver_cold_start_day_scaffold(cfg, year=1961, prepared_context=ctx)
    verify(
        first.completed_steps == 48
        and first.ready_for_first_day_end_state
        and first.initial_state_mode == "cold_start_no_restart",
        "origin",
    )
    z = first.first_step_coverage.initialized_payloads
    pp = z["diffuco_first_step_precall"].payload
    np.testing.assert_array_equal(z["stomate_cold_start_entry_state"].biomass, 0)
    verify(pp["lai"][0, 13] == 0 and pp["veget"][0, 13] == 1, "no previous establishment")
    packets.insert(0, z["cold_start_first_step_previous_state"])
    verify(len(packets) == 48, "cold coverage")
    output = d._driver_modelout_from_outputs(first.stomate_outputs, day_index=1, start_tstep=0, steps_per_stomate=48)
    daily = np.asarray(
        hybrid_run.daily(SimpleNamespace(day_end_state=first.first_day_end_state, daily_modelout=output))
    )
    entries = first.completed_entry_payloads
    out = []
    for i, (state, payload) in enumerate(zip(packets, entries, strict=True)):
        verify(
            int(payload["source_clock"].istp) == i + 1 == int(state.source_clock_runtime.last_applied_istp),
            "first day source",
        )
        prev = pp if i == 0 else packets[i - 1].fields_by_component["diffuco_previous_step_state"]
        daily_input = dict(
            lai=pp["lai"][0, 13],
            veget=pp["veget"][0, 13],
            vcmax=pp["assim_param"][0, 13, 0],
            temp_growth=pp["temp_growth"][0],
            inundation=z["diffuco_control_inundation"].payload["control_inudate"][0],
        )
        out.append(
            dict(
                clock=i + 1,
                humrel=prev["humrel"][0, 13],
                qsurf=prev["qsurf"][0],
                **daily_input,
                **exit_fields(state, payload),
            )
        )
    return first, packets, out, daily


def stack(rows):
    verify(rows and all(set(r) == set(rows[0]) for r in rows), "native observation fields")
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def exit_fields(packet, entry):
    f = packet.fields_by_component
    h = f["hydrol_previous_step_state"]
    t = f["thermosoil_previous_step_state"]
    d = f["diffuco_previous_step_state"]
    # orchestration 6951–6955 intentionally renames HYDROL vegstress.
    return dict(
        exit_humrel=d["humrel"][0, 13],
        exit_qsurf=d["qsurf"][0],
        growth=entry["humrel"][0, 13],
        gpp=entry["gpp"][0, 13],
        shumdiag=entry["shumdiag"][0],
        stempdiag=entry["stempdiag"][0],
        moisture=h["mc"][0, :, 3],
        liquid=h["mcl"][0, :, 3],
        roots=h["nroot"][0, 13],
        us=h["us"][0, 13, 3],
        temperature=t["ptn"][0, :, 13],
        pcapa_en=t["pcapa_en"][0, :, 13],
        frozen=h["profil_froz_hydro_ns"][0, :, 3],
        snowdz=entry["snowdz"][0],
        surface=d["temp_sol"][0],
        soilflx=t["soilflx"][0],
        soilcap=t["soilcap"][0],
    )


def hook(original, captured):
    def save(row):
        captured.append({k: np.array(v, copy=True) for k, v in row.items()})

    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        prev = kwargs["previous_state"]
        dif = d._previous_state_component_fields(prev, "diffuco_previous_step_state")
        plant = d._previous_state_component_fields(prev, SLOW)
        controls = kwargs.get("compiled_diffuco_day_inputs")
        if controls is None:
            # The first interval is outside the inner scan (orchestration
            # 12180–12192). Use the driver's exact binding for the other 47.
            controls = d._compiled_diffuco_day_inputs(kwargs["diffuco_day_static_cache"])
        # January's first interval may use a prebuilt input, in which
        # case the driver resolves its clock internally (7203–7207).
        source = kwargs.get("source_clock")
        row = dict(
            clock=result.next_state.source_clock_runtime.last_applied_istp if source is None else source.istp,
            humrel=dif["humrel"][0, 13],
            qsurf=dif["qsurf"][0],
            lai=plant["lai"][0, 13],
            veget=plant["veget"][0, 13],
            vcmax=controls.assim_param[0, 13, 0],
            temp_growth=controls.temp_growth[0],
            inundation=controls.control_inudate[0],
            **exit_fields(result.next_state, result.entry_payload),
        )
        jax.debug.callback(save, row, ordered=True)
        return result

    return observed


def freeze(bundle):
    """Retain exact dynamic leaves, including the two native PFT1 roughness NaNs."""
    arrays = {}
    for i, a in enumerate(jax.tree.leaves(bundle)):
        a = np.asarray(a)
        verify(a.dtype.kind in "fiub", "numeric driver state")
        arrays[f"leaf{i}"] = np.frombuffer(a.tobytes(), dtype=np.uint8)
    return arrays


def restart(bundle, folder, tag, log):
    actual = digest_state(d.previous_packet_from_fast_state(bundle))
    path = folder / (tag + ".npz")
    pin = store.saved(path, freeze(bundle))
    arrays = pkg.read_npz(path, pin)
    # Only the in-process authenticated schema supplies shapes and dtypes.
    leaves, tree = jax.tree.flatten(bundle)
    verify(len(arrays) == len(leaves), "restart structure")
    values = []
    for i, a in enumerate(leaves):
        ref = np.asarray(a)
        values.append(np.frombuffer(arrays[f"leaf{i}"].tobytes(), dtype=ref.dtype).reshape(ref.shape))
    restored = jax.tree.unflatten(tree, values)
    verify(control.delta(freeze(bundle), freeze(restored))["bits_different"] == 0, "restart bytes")
    verify(digest_state(d.previous_packet_from_fast_state(restored)) == actual, "restart digest")
    log[tag] = dict(
        file=pin, state=actual, leaves=len(leaves), clock=int(bundle.source_clock_runtime.last_applied_istp)
    )
    return jax.device_put(restored)


def after_first(cfg, ctx, first, year, row, days, log, *, observe, count, block, reload_at=None, explicit=False):
    """Use the native day-one packet and the original contiguous compiled blocks."""
    verify(0 < block <= count <= 364 and count % block == 0, "native block schedule")
    source = (year - 1961) * 365 + 1
    data, options = hybrid_block.admit(cfg, ctx, first, year, count)
    hybrid_run.check_year(data.forcing, year, row["co2"])
    for k in days.air._fields:
        np.testing.assert_array_equal(
            np.asarray(getattr(data.forcing, k)).reshape(count, 48),
            getattr(days.air, k)[source : source + count],
            err_msg=k,
        )
    if explicit:
        from .winter.native import verify_weather

        verify_weather(data.forcing, days, source, count)
    else:
        np.testing.assert_array_equal(data.forcing.precip_snow, 0)
    received = []
    fn = hybrid_block.evaluator(cfg, options, readout=hybrid_run.daily)
    name = "_paper_1961_next_step_runtime_result_compact"
    manager = patch.object(d, name, hook(getattr(d, name), received)) if observe else nullcontext()
    data = jax.block_until_ready(jax.device_put(data))
    carry = data.state
    out = []
    log["calls"] = []
    for offset in range(0, count, block):
        args = jax.block_until_ready((None, np.ones(4), None, hybrid_run.section(data, carry, offset, block)))
        if not offset:
            with patch.dict(d._COMPILED_SECHIBA_SCAN_CACHE, {}, clear=True), manager:
                execute, log["build"] = hybrid_check.build(fn, args)
        (carry, daily), timing = hybrid_run.measured(execute, *args)
        jax.effects_barrier()
        end = offset + block
        clock = (source + end) * 48
        verify(
            int(carry.source_clock_runtime.last_applied_istp) == clock and int(carry.tstep) == (end + 1) * 48 - 1,
            "end clock",
        )
        verify(len(received) == end * 48 if observe else not received, "callback count")
        log["calls"].append(dict(clock=clock, **timing))
        out.append(np.asarray(daily))
        print("observed" if observe else "plain", clock, len(received), flush=True)
        if reload_at is not None and not offset:
            carry = restart(carry, reload_at, "restart", log)
        log[str(clock)] = digest_state(d.previous_packet_from_fast_state(carry))
    return np.concatenate(out), received, carry


def integrate(folder, cfg, ctx, first, year, row, days, log, *, observe):
    """The original two 14-day calls per arm and one mid-window reload."""
    data, captured, _ = after_first(
        cfg,
        ctx,
        first,
        year,
        row,
        days,
        log,
        observe=observe,
        count=28,
        block=14,
        reload_at=folder if observe else None,
    )
    return data, captured


def run(args, record):
    verify(len(args.sites) == 1, "one pilot per process")
    case, _, days = phase_window.prepare(args.root, args.sites[0], record)
    cold = args.case == "origin"
    year = 1961 if cold else 1962
    record.update(
        year=year,
        diagnostic=True,
        through=year,
        first_clock=1 if cold else 17569,
        last_clock=(year - 1961) * 17520 + 1392,
    )
    baseline = case.full().days
    folder = args.output
    if cold:
        (cfg, ctx, first, row, initial, established), record["first_call"] = hybrid_run.measured(
            origin, args.root, case, record
        )
        record["origin"]["trace"] = store.saved(folder / "origin.npz", stack(initial))
        record["origin"]["daily_bits"] = control.delta(dict(day=baseline[0]), dict(day=established))
        verify(
            all(record["origin"][k]["identical"] for k in ("step1", "day1"))
            and record["origin"]["daily_bits"]["bits_different"] == 0,
            "cold control changed",
        )
        print("first day and native control matched", case.site, flush=True)
        jax.clear_caches()
        gc.collect()
    else:
        cfg, ctx, first, row, _ = sand_native.boundary(args.root, case, year)
        initial = []
    record.update(day1=row["first_sha"], year_pin=case.ref["years"][str(year)], binding=str(ctx.run_def_path))
    source = (year - 1961) * 365 + 1
    verify(
        np.array_equal(
            np.asarray(first.fields_by_component[SLOW]["biomass"])[0, 13, :, 0],
            audit.packet_fields(first)["column.plant.carbon"][:12],
        ),
        "initial carbon",
    )
    reference = baseline[source : source + 28]
    for mode in ("readout", "plain"):
        log = record[mode] = {}
        data, rows = integrate(folder, cfg, ctx, first, year, row, days, log, observe=mode == "readout")
        log["audit"] = hybrid_run.audit(data, baseline[source - 1, 6])
        log["ten"] = audit.ten(reference, data)
        log["historical"] = control.delta(dict(days=reference), dict(days=data))
        log["daily"] = store.saved(folder / (mode + ".npz"), dict(days=data))
        if mode == "readout":
            trace = stack(initial + rows)
            np.testing.assert_array_equal(trace["clock"], np.arange(record["first_clock"], record["last_clock"] + 1))
            verify(not trace["snowdz"].any(), "snow outside pilot")
            log["trace"] = store.saved(folder / "trace.npz", trace)
            instrumented = data
            jax.clear_caches()
            gc.collect()
    record["delta"] = control.delta(dict(days=data), dict(days=instrumented))
    changes = [k for k in record["plain"] if k.isdigit() and record["plain"][k] != record["readout"][k]]
    record["state_changes"] = changes
    record["passed"] = not (
        changes or record["delta"]["bits_different"] or record["plain"]["historical"]["bits_different"]
    )
    print(
        "physical controls", case.site, year, record["passed"], record["delta"]["bits_different"], changes, flush=True
    )


if __name__ == "__main__":
    experiment.execute(run, sites=(phase_window.COLD, phase_window.WARM), cases=("origin", "january"))
