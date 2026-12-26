"""Short full-JAX reference windows with an observation-only SECHIBA trace.

Run in a dedicated process. The callback is attached only while tracing the
unchanged D5 evaluator. Its result never enters the physical state or restart.
"""

import json
from unittest.mock import patch

import numpy as np

from research.monthly_coarse_graining import compact_driver, hybrid_run, native_return
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import verify

from .evidence import audit


def boundary(root, case, year):
    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

    folder = case.paths["native"]
    clock = (year - 1961) * 17520

    def annual(y):
        return json.loads(audit.checked(folder / str(y) / "year.json", case.ref["years"][str(y)]))

    row = annual(year)
    cls = case.weather["njsc"]
    first = pairs.checkpoint(folder / str(year), "day1", row["first_sha"], clock + 48, 47, cls)
    cfg = root / "configs/orchidee_man_250919.yaml"
    path = folder / str(year) / "used_run.def"
    if year == 1961:
        # multisoil_restart copied 1961–62 after the original D5 interruption.
        # DIM2 still binds the packet to the absolute path of the producing deck.
        verify(
            case.ref["prior"] == "native-01" and case.ref["prefix_pin"] == case.ref["years"]["1962"],
            "unexpected D5 recovery",
        )
        prior = case.parent / case.ref["prior"]
        audit.checked(prior / "inputs.json", case.ref["prior_receipt"])
        audit.checked(prior / "1961/year.json", case.ref["years"]["1961"])
        audit.checked(prior / "1961/day1.pkl", row["first_sha"])
        path = prior / "1961/used_run.def"
    verify(path.read_bytes() == case.deck, "year deck")
    ctx = d.prepare_paper_1961_driver_context(
        cfg,
        year=year,
        used_run_def_path=path,
        reference_run_dir=resolve_paper_landpoint_reference(root, case.site).output_dir,
    )
    if year == 1961:
        ctx = d._paper_native_initialization_context(ctx, year=year)
    else:
        prev = annual(year - 1)
        final = pairs.checkpoint(folder / str(year - 1), "final", prev["final"], clock, 17519, cls)
        ctx = compact_driver.rebind(ctx, final.source_clock_runtime, year)
    verify(first.source_clock_runtime.binding == d._source_clock_setup(ctx).binding, "native binding")
    verify(native_return.effective(ctx, row["parameters"], row["arjv"]) == row["before"] == row["after"], "arm")
    return cfg, ctx, first, row, path


def observation(state, thermal):
    f = state.fields_by_component
    h = f["hydrol_previous_step_state"]
    d = f["diffuco_previous_step_state"]
    t = f["thermosoil_previous_step_state"]
    if thermal:
        return dict(
            temperature=t["ptn"][0, :, 13],
            bare_temperature=t["ptn"][0, :, 0],
            surface=d["temp_sol"][0],
            frozen=h["profil_froz_hydro_ns"][0, :, 3],
            snowdz=f["enerbil_previous_step_state"]["snowdz"][0],
            mc=h["mc"][0, :, 3],
        )
    return dict(
        mc=h["mc"][0, :, 3],
        roots=h["nroot"][0, 13],
        us=h["us"][0, 13, 3],
        store=h["qsintveg"][0, 13],
        limit=h["evap_bare_lim"][0],
        humrel=d["humrel"][0, 13],
        surface=d["temp_sol"][0],
        qsurf=d["qsurf"][0],
        rstruct=d["rstruct"][0, 13],
        soilflx=t["soilflx"][0],
        temperature=t["ptn"][0, :, 13],
    )


def observer(original, first, last, captured, thermal):
    import jax

    def save(clock, row):
        captured.append((int(clock), {k: np.array(v, copy=True) for k, v in row.items()}))

    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        clock = kwargs["source_clock"].istp
        row = observation(result.next_state, thermal)
        row["gpp"] = result.entry_payload["gpp"][0, 13]

        def collect():
            jax.debug.callback(save, clock, row, ordered=True)

        jax.lax.cond((clock >= first) & (clock <= last), collect, lambda: None)
        return result

    return observed


def capture(root, case, year, lo, hi, weather, reference, *, thermal=False):
    """Use the same 28-day blocks as D5. Record only the requested half hours."""
    import jax

    from jax_orchidee.driver import orchestration as d
    from research.monthly_coarse_graining import hybrid_block, hybrid_check

    cfg, ctx, first, row, path = boundary(root, case, year)
    count = ((hi - 2) // 28 + 1) * 28
    data, options = hybrid_block.admit(cfg, ctx, first, year, count)
    hybrid_run.check_year(data.forcing, year, row["co2"])
    offset = (year - 1961) * 365
    for field in weather.air._fields:
        np.testing.assert_array_equal(
            np.asarray(getattr(data.forcing, field)).reshape(count, 48),
            getattr(weather.air, field)[offset + 1 : offset + 1 + count],
            err_msg=field,
        )
    np.testing.assert_array_equal(data.forcing.precip_snow, 0)
    start, stop = (offset + lo - 1) * 48 + 1, (offset + hi) * 48
    captured, chunks = [], []
    fn = hybrid_block.evaluator(cfg, options, readout=hybrid_run.daily)
    data = jax.device_put(data)
    carry = data.state
    name = "_paper_1961_next_step_runtime_result_compact"
    hook = observer(getattr(d, name), start, stop, captured, thermal)
    with patch.object(d, name, hook):
        for i in range(0, count, 28):
            args = (None, np.ones(4), None, hybrid_run.section(data, carry, i, 28))
            if i == 0:
                run, _ = hybrid_check.build(fn, args)
            carry, daily = run(*args)
            verify(int(carry.source_clock_runtime.last_applied_istp) == (offset + i + 29) * 48, "native block clock")
            chunks.append(np.asarray(daily))
            print("native block", year, i + 29, len(captured), flush=True)
        jax.effects_barrier()
    captured.sort(key=lambda pair: pair[0])
    np.testing.assert_array_equal([k for k, _ in captured], np.arange(start, stop + 1))
    days = np.concatenate(chunks)
    baseline = reference[offset + 1 : offset + count + 1]
    check = audit.ten(baseline, days)
    check.update(
        different=int(np.count_nonzero(days != baseline)),
        day1_sha=row["first_sha"],
        year_pin=case.ref["years"][str(year)],
        deck_path=str(path),
        source_clock=[start, stop],
    )
    fields = {key: np.stack([v[key] for _, v in captured]) for key in captured[0][1]}
    verify(all(np.isfinite(v).all() for v in fields.values()), "nonfinite trace")
    np.testing.assert_allclose(fields["gpp"].reshape(-1, 48).sum(1), days[lo - 2 : hi - 1, 0], rtol=1e-13, atol=1e-13)
    return fields, days, check
