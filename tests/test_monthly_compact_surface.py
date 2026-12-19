"""Warm two-slot CONDVEG parity and recorded driver-boundary recurrence."""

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

from jax_orchidee.driver.init import parse_run_def
from jax_orchidee.sechiba import condveg as cv
from research.monthly_coarse_graining.compact_surface import (
    CompactSurfaceStatic,
    build_static,
    compact_surface_state_from_packet,
    compact_surface_step,
    litter_drysoil_frac,
    surface_swnet,
)


def compare(expected, actual):
    expected, actual = np.asarray(expected), np.asarray(actual)
    np.testing.assert_allclose(expected, actual, rtol=2e-11, atol=2e-10)
    return float(np.max(np.abs(expected - actual)))


def synthetic_inputs():
    vegetation = jnp.zeros((1, 14)).at[:, 13].set(0.6)
    maximum = jnp.zeros((1, 14)).at[:, 13].set(1.0)
    lai = jnp.zeros_like(vegetation).at[:, 13].set(1.5)
    height = jnp.full_like(vegetation, 30.0).at[:, 0].set(0.0)
    zlev, temp_air, pb, u, v = map(jnp.asarray, ([50.0], [300.0], [1000.0], [4.0], [2.0]))
    base_alb = jnp.array([[0.1039, 0.1889]])
    leaf_band = jnp.array([0.0397, 0.227])
    static = CompactSurfaceStatic(base_alb, leaf_band, 0.01, 0.1, 0.66, 0.001)
    snowdz = jnp.zeros((1, 3))
    dry = jnp.array([0.88])
    return vegetation, maximum, lai, height, (zlev, temp_air, pb, u, v), static, snowdz, dry


def synthetic_parity():
    vegetation, maximum, lai, height, air, static, snowdz, dry = synthetic_inputs()
    zlev, temp_air, pb, u, v = air
    zero = jnp.zeros(1)
    leaf_vis = jnp.zeros(14).at[13].set(static.leaf_albedo[0])
    leaf_nir = jnp.zeros(14).at[13].set(static.leaf_albedo[1])
    reference = cv.condveg_main_minimal(
        snow=zero, snow_age=zero, snow_nobio=zero[:, None], snow_nobio_age=zero[:, None],
        snowrho=jnp.full_like(snowdz, 50.0), snowdz=snowdz,
        veget=vegetation, veget_max=maximum, frac_nobio=zero[:, None], totfrac_nobio=zero,
        zlev=zlev, height=height, temp_air=temp_air, pb=pb, u=u, v=v, lai=lai,
        emis_scal=1.0, z0_bare=static.z0_bare, min_wind=static.min_wind,
        height_displacement=static.height_displacement, z0_ice=static.z0_ice,
        drysoil_frac=dry, tot_bare_soil=maximum[:, 0] + maximum[:, 13] - vegetation[:, 13],
        alb_bg_modis=True, soilalb_bg=static.soilalb_bg, alb_leaf_vis=leaf_vis,
        alb_leaf_nir=leaf_nir, fixed_snow_albedo=0.5,
    )
    retained = jnp.array([0, 13])
    inputs = tuple(jnp.take(x, retained, axis=1) for x in (vegetation, maximum, lai, height))
    error, result = checkify.checkify(compact_surface_step)(*inputs, *air, static, snowdz=snowdz, drysoil_frac=dry)
    error.throw()
    state = result.next_state
    errors = {name: compare(getattr(reference, name), getattr(state, name)) for name in (
        "albedo", "emis", "z0m", "z0h", "roughheight", "frac_snow_veg", "frac_snow_nobio"
    )}
    errors["roughheight_pft_active"] = compare(reference.roughheight_pft[:, 13], state.roughheight_pft[:, 1])
    errors["alb_bare"] = compare(reference.alb_bare, result.alb_bare)
    errors["alb_veget"] = compare(reference.alb_veget, result.alb_veget)
    errors["drysoil_frac"] = compare(dry, result.drysoil_frac)
    # Actual MODIS source branch is independent of a change in drysoil fraction.
    error, changed = checkify.checkify(compact_surface_step)(
        *inputs, *air, static, snowdz=snowdz, drysoil_frac=1.0 - dry,
    )
    error.throw()
    errors["drysoil_intervention_albedo"] = compare(result.next_state.albedo, changed.next_state.albedo)
    print("14-slot synthetic parity", errors)
    return errors


def test_compact_surface_source_parity():
    synthetic_parity()


def test_surface_warm_guard():
    vegetation, maximum, lai, height, air, static, snowdz, dry = synthetic_inputs()
    retained = jnp.array([0, 13])
    inputs = tuple(jnp.take(x, retained, axis=1) for x in (vegetation, maximum, lai, height))
    error, _ = checkify.checkify(compact_surface_step)(
        *inputs, *air, static, snowdz=snowdz.at[:, 0].set(0.1), drysoil_frac=dry,
    )
    assert "zero snow depth" in error.get()


def validation(root, output):
    base = root / "outputs/research/monthly_coarse_graining"
    compiled = jax.jit(checkify.checkify(compact_surface_step))
    results = {}
    for site in ("109", "359"):
        bundle = base / f"roll_20261219/bundles/{site}-control"
        frame_dir = base / f"compact_20261219/frames-v2/{site}"
        archive = frame_dir / "boundary.npz"
        capture = json.loads((frame_dir / "run.json").read_text(encoding="utf-8"))
        if capture["verified"] != 2:
            raise ValueError(f"{site}: two-day zero-change capture not verified")
        packet = pickle.loads((bundle / "start.pkl").read_bytes())["state"]
        values = parse_run_def(bundle / "used_run.def")
        static = build_static(packet, values)
        state = compact_surface_state_from_packet(packet)
        with np.load(archive) as file:
            keys = [key for key in file.files if key.startswith(("surface__", "exchange__", "energy__"))]
            data = {key: file[key] for key in (*keys, "litter", "dz", "heat__snowdz")}
        maxima = {}
        snapshots = {}

        def check(name, expected, actual, row):
            difference = compare(expected, actual)
            maxima[name] = max(maxima.get(name, 0.0), difference)
            if row in (0, 47, 48, 95):
                snapshots.setdefault(str(row), {})[name] = difference

        for day in range(2):
            for step in range(48):
                row = day * 48 + step

                def frame(name):
                    return jnp.asarray(data[name][day, step])

                def point(name):
                    return frame(name).reshape(1)

                check("inlet_z0m", point("exchange__z0m"), state.z0m, row)
                check("inlet_z0h", point("exchange__z0h"), state.z0h, row)
                check("inlet_roughheight", point("exchange__roughheight"), state.roughheight, row)
                check("inlet_wind_z0", point("exchange__wind_z0"), state.z0m, row)
                check("inlet_emis", point("energy__emis"), state.emis, row)
                check("SWnet", point("energy__swnet"), surface_swnet(state, point("exchange__swdown")), row)
                check("background_albedo", frame("surface__soilalbedo_bg"), static.soilalb_bg, row)
                vegetation = jnp.stack((jnp.zeros(1), point("exchange__veget")), axis=1)
                maximum = jnp.stack((jnp.zeros(1), point("exchange__veget_max")), axis=1)
                lai = jnp.stack((jnp.zeros(1), point("exchange__lai")), axis=1)
                height = jnp.take(frame("surface__height"), jnp.array([0, 13]), axis=1)
                air = tuple(point(name) for name in (
                    "exchange__zlev", "energy__temp_air", "energy__pb", "energy__u", "energy__v"
                ))
                dry = litter_drysoil_frac(frame("litter"), frame("dz")).reshape(1)
                error, result = compiled(
                    vegetation, maximum, lai, height, *air, static,
                    snowdz=frame("heat__snowdz")[None, :], drysoil_frac=dry,
                )
                error.throw()
                state = result.next_state
                for name in ("albedo", "emis", "z0m", "z0h", "roughheight"):
                    check(name, frame(f"surface__{name}"), getattr(state, name), row)
                check("roughheight_pft_active", point("surface__roughheight"), state.roughheight_pft[:, 1], row)
                for name in ("alb_bare", "alb_veget", "drysoil_frac"):
                    check(name, frame(f"surface__{name}"), getattr(result, name), row)
        hashes = {}
        for path in (bundle / "start.pkl", bundle / "used_run.def", archive, frame_dir / "run.json"):
            with path.open("rb") as stream:
                hashes[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        results[site] = dict(steps=96, maximum_absolute_error=maxima,
                             first_last_day_boundary_errors=snapshots, input_sha256=hashes)
        print(site, maxima, flush=True)
    (output / "observed.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import jax_orchidee
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("E:/ORCHIDEE-MAN-JAX"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started, cpu_started = perf_counter(), process_time()
    print(sys.executable, jax_orchidee.__file__, jax.__version__, jax.config.x64_enabled, flush=True)
    synthetic = synthetic_parity()
    test_surface_warm_guard()
    (args.output / "synthetic.json").write_text(json.dumps(synthetic, indent=2), encoding="utf-8")
    validation(args.root, args.output)
    source = Path(__file__).resolve().parents[1] / "research/monthly_coarse_graining/compact_surface.py"
    proc = psutil.Process()
    runtime = dict(python=sys.executable, imported_package=jax_orchidee.__file__, jax=jax.__version__,
                   numpy=np.__version__, backend=jax.default_backend(), x64=jax.config.x64_enabled,
                   affinity=proc.cpu_affinity(), command=sys.argv, wall_s=perf_counter()-started,
                   cpu_s=process_time()-cpu_started, peak_working_set_mib=proc.memory_info().peak_wset/2**20,
                   code_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   validation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
