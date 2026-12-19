"""Two-slot parity and checkpoint-based heat validation for the warm path."""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path
from time import perf_counter, process_time

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.parameters.vertical_soil import vertical_soil_init
from jax_orchidee.sechiba import thermosoil as th
from research.monthly_coarse_graining.compact_heat import (
    CompactHeatMoisture,
    CompactHeatState,
    CompactHeatStatic,
    HeatMaterialProposal,
    compact_heat_state_from_packet,
    compact_heat_step,
)


RETAINED = np.array([0, 13])


def static_inputs(njsc, refsoc, veget_max, run_def=None):
    if run_def is None:
        grid = vertical_soil_init()
        dz1 = 1.0 / np.diff(grid.znt)
        dz5 = (grid.zlt[:-1] - grid.znt[:-1]) * dz1
    else:
        from jax_orchidee.driver.stomate_boundary import paper_case_cwrr_vertical_soil_grid_from_used_run_def

        grid = paper_case_cwrr_vertical_soil_grid_from_used_run_def(run_def)
        dz1, dz5 = grid.dz1, grid.dz5
    return CompactHeatStatic(
        jnp.asarray(njsc), jnp.asarray(refsoc), jnp.asarray(veget_max),
        jnp.asarray(grid.dlt), jnp.asarray(dz1), jnp.asarray(grid.zlt),
        jnp.asarray(grid.znt), jnp.asarray(dz5), 1800.0,
    )


def select_slots(value):
    return jnp.take(jnp.asarray(value), RETAINED, axis=-1)


def synthetic_inputs():
    veg = jnp.zeros((1, 14)).at[:, 13].set(1.0)
    grid = vertical_soil_init()
    static = static_inputs(jnp.array([2]), jnp.full((1, 32), 1200.0), veg)
    ptn = jnp.broadcast_to(296.0 + 1.5 * jnp.exp(-static.znt[None, :, None]), (1, 32, 14))
    wet = jnp.full_like(ptn, 0.38)
    c = ptn[:, 1:, :] * 0.5
    d = jnp.full_like(c, 0.5)
    snow_temp = jnp.full((1, 3), 273.15)
    snow_rho = jnp.zeros_like(snow_temp)
    snow_dz = jnp.zeros_like(snow_temp)
    old = CompactHeatState(
        ptn, c, d, jnp.full((1, 3), 148.0), jnp.full((1, 3), 0.5), jnp.full((1,), 0.5),
        jnp.full_like(ptn, 1.8e6), jnp.array([296.0]), jnp.array([65000.0]), jnp.array([-20.0]), wet,
        jnp.full((1, 14), 65000.0), jnp.full((1, 14), -20.0), ptn[:, :11, 13],
    )
    mc = 0.22 + 0.05 * jnp.exp(-static.znt[None, :11] / 0.3)
    tmc = mc * jnp.asarray(grid.dlt[:11])[None, :] * 1000.0
    pft_mc = mc[..., None] * veg[:, None, :]
    pft_tmc = tmc[..., None] * veg[:, None, :]
    moisture = CompactHeatMoisture(mc / 0.45, mc, mc, tmc, pft_mc, pft_mc, pft_tmc)
    reduced = old._replace(
        ptn=select_slots(old.ptn), cgrnd=select_slots(old.cgrnd), dgrnd=select_slots(old.dgrnd),
        pcapa_en=select_slots(old.pcapa_en), shum_ngrnd_permalong=select_slots(old.shum_ngrnd_permalong),
        soilcap_pft=select_slots(old.soilcap_pft), soilflx_pft=select_slots(old.soilflx_pft),
    )
    small_moisture = moisture._replace(
        mc_layh_pft=select_slots(moisture.mc_layh_pft),
        mcl_layh_pft=select_slots(moisture.mcl_layh_pft),
        tmc_layh_pft=select_slots(moisture.tmc_layh_pft),
    )
    small_static = static._replace(veget_max=select_slots(veg))
    snow = dict(snowrho=snow_rho, snowtemp=snow_temp, snowdz=snow_dz)
    return old, moisture, static, reduced, small_moisture, small_static, snow


def compare(a, b):
    a, b = np.asarray(a), np.asarray(b)
    np.testing.assert_allclose(a, b, rtol=2e-11, atol=2e-8)
    return float(np.max(np.abs(a - b)))


def synthetic_source_parity():
    full, moisture14, static14, state, moisture, static, snow = synthetic_inputs()
    ts, pb = jnp.array([298.0]), jnp.array([1000.0])
    z = jnp.zeros((1,))
    expected = th.thermosoil_explicit_step(
        **moisture14._asdict(),
        **snow,
        ptn=full.ptn, cgrnd=full.cgrnd, dgrnd=full.dgrnd,
        cgrnd_snow=full.cgrnd_snow, dgrnd_snow=full.dgrnd_snow,
        temp_sol_new=ts, temp_sol_new_pft=jnp.broadcast_to(ts[:, None], (1, 14)),
        njsc=static14.njsc, veget_max=static14.veget_max, pb=pb,
        dlt=static14.dlt, dz1=static14.dz1, zlt=static14.zlt, znt=static14.znt,
        dz5=static14.dz5, dt_sechiba=1800.0, lambda_thermal=static14.znt[0] * static14.dz1[0],
        frac_snow_veg=z, frac_snow_nobio=z[:, None], totfrac_nobio=z,
        temp_sol_beg=full.temp_sol_beg, soilcap_initial=full.soilcap,
        pcapa_en_previous=full.pcapa_en, refsoc=static14.refsoc,
        shum_ngrnd_permalong_previous=full.shum_ngrnd_permalong,
        veget_mask_2d=jnp.ones((1, 14), dtype=bool),
    )
    error, result = checkify.checkify(compact_heat_step)(state, moisture, ts, pb, static, **snow)
    error.throw()
    actual = result.next_state
    pairs = {
        "ptn": (actual.ptn, select_slots(expected.profile.ptn)),
        "cgrnd": (actual.cgrnd, select_slots(expected.coef.soil.cgrnd)),
        "dgrnd": (actual.dgrnd, select_slots(expected.coef.soil.dgrnd)),
        "pcapa": (result.pcapa, select_slots(expected.getdiff.pcapa)),
        "pkappa": (result.pkappa, select_slots(expected.getdiff.pkappa)),
        "soilcap": (actual.soilcap, expected.coef.soilcap),
        "soilflx": (actual.soilflx, expected.coef.soilflx),
        "cgrnd_snow": (actual.cgrnd_snow, expected.coef.cgrnd_snow),
        "dgrnd_snow": (actual.dgrnd_snow, expected.coef.dgrnd_snow),
        "lambda_snow": (actual.lambda_snow, expected.coef.lambda_snow),
        "stempdiag": (actual.stempdiag, expected.profile.stempdiag),
        "wetness": (actual.shum_ngrnd_permalong, select_slots(expected.final.deephum_prof)),
        "surface_energy": (result.surfheat_incr, expected.energy.surfheat_incr),
        "coldcont_incr": (result.coldcont_incr, expected.energy.coldcont_incr),
    }
    differences = {key: compare(*pair) for key, pair in pairs.items()}

    # An exact proposal must reproduce the source-material branch including
    # the snow-free boundary coefficients, which still depend on snow properties.
    proposal = HeatMaterialProposal(result.pcapa[..., 1], result.pkappa[..., 1])
    error, proposed = checkify.checkify(compact_heat_step)(
        state, moisture, ts, pb, static, **snow, material_proposal=proposal,
    )
    error.throw()
    differences["exact_proposal"] = max(
        compare(a, b) for a, b in zip(jax.tree.leaves(proposed), jax.tree.leaves(result), strict=True)
    )
    print("14-slot synthetic parity", differences)
    return differences


def test_compact_heat_matches_full_source():
    synthetic_source_parity()


def test_compact_heat_warm_guard():
    _, _, _, state, moisture, static, snow = synthetic_inputs()
    invalid_snow = {**snow, "snowdz": snow["snowdz"].at[0, 0].set(0.01)}
    error, _ = checkify.checkify(compact_heat_step)(
        state, moisture, jnp.array([298.0]), jnp.array([1000.0]), static, **invalid_snow
    )
    assert "zero snow depth" in error.get()


def validate_observed(root, output, frame_dir, sites):
    """One continuous two-day heat recurrence from the observed entry state."""
    base = root / "outputs/research/monthly_coarse_graining"
    studies = {
        "109": base / "annual_horizon_20261219/109-boundary/stages.npz",
        "359": base / "stages_20261218/359-boundary/stages.npz",
    }
    compiled = jax.jit(checkify.checkify(compact_heat_step))
    report_path = output / "observed.json"
    reports = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    for site in sites:
        path = studies[site]
        bundle = base / f"roll_20261219/bundles/{site}-control"
        packet = pickle.loads((bundle / "start.pkl").read_bytes())["state"]
        fields = packet.fields_by_component
        state = compact_heat_state_from_packet(packet)
        static = static_inputs(
            fields["hydrol_previous_step_state"]["njsc"],
            fields["thermosoil_previous_step_state"]["refSOC"],
            select_slots(fields["slowproc_stomate_previous_step_state"]["veget_max"]),
            run_def=bundle / "used_run.def",
        )
        supplement_path = frame_dir / site / "boundary.npz"
        with np.load(supplement_path) as archive:
            supplement = {name: archive[name] for name in archive.files if name.startswith("heat__")}
        src_keys = set(supplement)
        days = int(supplement["heat__temp_sol_new"].shape[0])
        with np.load(path) as archive:
            stage = {name: archive[name][:days].copy() for name in (
                "pb", "ptn", "cgrnd", "dgrnd", "pcapa", "pkappa", "stempdiag", "soilcap", "soilflx"
            )}

        def read(name):
            return supplement[f"heat__{name}"]

        # Source native annual entry may recompute thermal initialization.
        # Prefer that captured entry over the pre-initialization checkpoint.
        initial = {}
        for name in state._fields:
            if f"heat__inlet_{name}" in src_keys:
                value = read(f"inlet_{name}")[0, 0][None, ...]
                if name in {"ptn", "cgrnd", "dgrnd", "pcapa_en", "shum_ngrnd_permalong", "soilcap_pft", "soilflx_pft"}:
                    value = select_slots(value)
                initial[name] = jnp.asarray(value)
        state = state._replace(**initial)
        maxima = {}
        slot_fields = {"ptn", "cgrnd", "dgrnd", "pcapa", "pkappa", "pcapa_en", "shum_ngrnd_permalong",
                       "soilcap_pft", "soilflx_pft", "ptn_beg"}

        def update_error(name, current, expected):
            diff = compare(current, expected)
            maxima[name] = max(maxima.get(name, 0.0), diff)

        for day in range(days):
            for step in range(48):
                def frame(name):
                    return jnp.asarray(read(name)[day, step])[None, ...]

                for name in state._fields:
                    if f"heat__inlet_{name}" in src_keys:
                        value = frame(f"inlet_{name}")
                        if name in slot_fields:
                            value = select_slots(value)
                        update_error(f"inlet_{name}", getattr(state, name), value)
                values = {name: frame(name) for name in CompactHeatMoisture._fields}
                for name in ("mc_layh_pft", "mcl_layh_pft", "tmc_layh_pft"):
                    values[name] = select_slots(values[name])
                moisture = CompactHeatMoisture(**values)
                pb = jnp.asarray(stage["pb"][day, step]).reshape(1)
                error, result = compiled(
                    state, moisture, frame("temp_sol_new"), pb, static,
                    snowrho=frame("snowrho"), snowtemp=frame("snowtemp"), snowdz=frame("snowdz"),
                )
                error.throw()
                state = result.next_state
                for name in ("ptn", "cgrnd", "dgrnd", "pcapa", "pkappa", "stempdiag", "soilcap", "soilflx"):
                    value = getattr(state, name) if name in state._fields else getattr(result, name)
                    expected = stage[name][day, step][None, ...]
                    if name in slot_fields:
                        expected = select_slots(expected)
                    update_error(name, value, expected)
                for name in ("cgrnd_snow", "dgrnd_snow", "lambda_snow", "pcapa_en", "shum_ngrnd_permalong", "temp_sol_beg", "soilcap_pft", "soilflx_pft", "surfheat_incr", "coldcont_incr", "ptn_beg"):
                    if f"heat__{name}" not in src_keys:
                        continue
                    value = getattr(state, name) if name in state._fields else getattr(result, name)
                    expected = frame(name)
                    if name in slot_fields:
                        expected = select_slots(expected)
                    update_error(name, value, expected)
        inputs = (bundle / "start.pkl", bundle / "used_run.def", path, supplement_path)
        hashes = {}
        for item in inputs:
            with item.open("rb") as stream:
                hashes[str(item)] = hashlib.file_digest(stream, "sha256").hexdigest()
        reports[site] = dict(steps=days * 48, initial_fields=sorted(initial), maximum_absolute_error=maxima,
                             input_sha256=hashes)
        print(site, reports[site], flush=True)
        output.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("E:/ORCHIDEE-MAN-JAX"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--site", action="append", choices=("109", "359"))
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    import psutil
    import jax_orchidee

    started, cpu_started = perf_counter(), process_time()
    print(sys.executable, jax.__version__, jax.config.x64_enabled, flush=True)
    synthetic = synthetic_source_parity()
    test_compact_heat_warm_guard()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "synthetic.json").write_text(json.dumps(synthetic, indent=2), encoding="utf-8")
    if not args.synthetic_only:
        frame_dir = args.frames or args.root / "outputs/research/monthly_coarse_graining/compact_20261219/frames-v2"
        validate_observed(args.root, args.output, frame_dir, args.site or ("109", "359"))
    source = Path(__file__).resolve().parents[1] / "research/monthly_coarse_graining/compact_heat.py"
    proc = psutil.Process()
    runtime = dict(python=sys.executable, jax_version=jax.__version__, numpy_version=np.__version__,
                   imported_package=jax_orchidee.__file__, backend=jax.default_backend(),
                   x64=jax.config.x64_enabled, affinity=proc.cpu_affinity(), argv=sys.argv,
                   code_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   validation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   wall_s=perf_counter()-started, cpu_s=process_time()-cpu_started,
                   peak_working_set_mib=proc.memory_info().peak_wset/2**20)
    (args.output / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
