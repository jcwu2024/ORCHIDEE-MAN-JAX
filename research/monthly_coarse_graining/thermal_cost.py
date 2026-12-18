"""Conditional CPU timing of source thermal properties and thermal advancement."""

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

from .paired_cost import paired, pin


def build(batch, slots=14):
    import jax.numpy as jnp
    import numpy as np

    from jax_orchidee.parameters.vertical_soil import vertical_soil_init
    from jax_orchidee.sechiba import thermosoil as th

    grid = vertical_soil_init()
    assert (grid.nslm, grid.ngrnd, grid.depth_max_t) == (11, 32, 38.0)
    levels, nvm = grid.ngrnd, slots
    z = grid.znt[None, None, :, None]
    t = np.arange(48)[:, None, None, None] * (2 * np.pi / 48)
    site = np.linspace(-1.0, 1.0, batch)[None, :, None, None]
    surface = 298.0 + 5.0 * np.sin(t[:, :, 0, 0]) + 1.5 * site[:, :, 0, 0]
    temperature = 297.0 + site + 4.0 * np.exp(-z / 0.15) * np.sin(t - z / 0.15)
    temperature = np.broadcast_to(temperature, (48, batch, levels, nvm)).copy()
    moisture = (0.24 + 0.04 * site + 0.025 * np.exp(-z / 0.5) * np.sin(t))[:, :, :, 0]
    data = tuple(jnp.asarray(x) for x in (temperature, moisture, surface, np.roll(surface, -1, axis=0)))
    direction = tuple(jnp.full_like(x, val) for x, val in zip(data, (0.1, 0.01, 0.1, 0.1)))
    veget = jnp.zeros((batch, nvm)).at[:, nvm - 1].set(1.0)
    mask = veget > 0
    dlt, zlt = jnp.asarray(grid.dlt), jnp.asarray(grid.zlt)
    dz1 = jnp.asarray(1.0 / np.diff(grid.znt))
    lambda_thermal = float(grid.znt[0] / (grid.znt[1] - grid.znt[0]))
    lai_flag = jnp.zeros(nvm, dtype=bool)
    snowdz = jnp.zeros((batch, 3))
    snowrho = jnp.zeros((batch, 3))
    snowtemp = jnp.full((batch, 3), 273.15)
    pb = jnp.full((batch,), 1000.0)  # hPa
    zero = jnp.zeros(batch)
    snow_nobio = jnp.zeros((batch, 1))
    organic = 0.03 * np.exp(-grid.znt[None, :, None] / 0.5)
    organic = jnp.asarray(np.broadcast_to(organic, (batch, levels, nvm)).copy())

    def material_one(frame):
        ptn, mc, _, _ = frame
        njsc = jnp.full((batch,), 2, dtype=jnp.int32)
        # Inputs to getdiff are already on the thermal grid, after HUMLEV.
        wetness = jnp.broadcast_to((mc / 0.45)[:, :, None], ptn.shape)
        tmc = mc[:, :, None] * dlt[None, :, None] * 1000.0 * veget[:, None, :]
        res = th.thermosoil_getdiff_explicit(
            ptn=ptn,
            njsc=njsc,
            veget_max=veget,
            shum_ngrnd_permalong=wetness,
            mc_layt=mc,
            tmc_layt_pft=tmc,
            snowrho=snowrho,
            snowtemp=snowtemp,
            pb=pb,
            dlt=dlt,
            zx1=organic,
            ok_laidev=lai_flag,
            veget_mask_2d=mask,
            nslm=grid.nslm,
        )
        return res.pcapa, res.pkappa, res.pcapa_snow, res.pkappa_snow

    def advance_one(frame, mat):
        ptn, _, ts, next_ts = frame
        cap, cond, snow_cap, snow_cond = mat
        coefficients = th.thermosoil_coef_explicit_snow(
            ptn=ptn,
            ptn_pftmean=jnp.sum(ptn * veget[:, None, :], axis=2),
            pcapa=cap,
            pkappa=cond,
            pcapa_snow=snow_cap,
            pkappa_snow=snow_cond,
            snowdz=snowdz,
            snowtemp=snowtemp,
            temp_sol_new=ts,
            temp_sol_new_pft=jnp.broadcast_to(ts[:, None], veget.shape),
            veget_max=veget,
            ok_laidev=lai_flag,
            dlt=dlt,
            dz1=dz1,
            zlt=zlt,
            dt_sechiba=1800.0,
            lambda_thermal=lambda_thermal,
            frac_snow_veg=zero,
            frac_snow_nobio=snow_nobio,
            totfrac_nobio=zero,
            veget_mask_2d=mask,
        )
        profile = th.thermosoil_profile_explicit_snow(
            ptn=ptn,
            cgrnd=coefficients.soil.cgrnd,
            dgrnd=coefficients.soil.dgrnd,
            cgrnd_snow=coefficients.cgrnd_snow,
            dgrnd_snow=coefficients.dgrnd_snow,
            temp_sol_new=next_ts,
            snowtemp=snowtemp,
            veget_max=veget,
            frac_snow_veg=zero,
            frac_snow_nobio=snow_nobio,
            totfrac_nobio=zero,
            veget_mask_2d=mask,
            nslm=grid.nslm,
        )
        return (
            coefficients.soilcap,
            coefficients.soilflx,
            coefficients.soil.cgrnd,
            coefficients.soil.dgrnd,
            coefficients.cgrnd_snow,
            coefficients.dgrnd_snow,
            coefficients.soil.soilcap_pft,
            coefficients.soil.soilflx_pft,
            profile.ptn,
            profile.stempdiag,
            cap,
        )

    import jax

    def material(data):
        return jax.lax.map(material_one, data)

    def advance(data, mat):
        return jax.lax.map(lambda row: advance_one(*row), (data, mat))

    def whole(data):
        return jax.lax.map(lambda row: advance_one(row, material_one(row)), data)

    return data, direction, material, advance, whole, material_one, advance_one


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np
    from jax.experimental import checkify

    import jax_orchidee

    assert proc.cpu_affinity() == [args.cpu] and jax.default_backend() == "cpu" and jax.config.x64_enabled
    started = perf_counter()
    from .delivery_capture import sha

    data, direction, material, advance, whole, material_one, advance_one = build(args.batch, args.slots)
    args.output.mkdir(parents=True, exist_ok=True)
    assert not any(args.output.iterdir()), "output directory must be empty"
    rec = dict(
        cpu=args.cpu,
        slots=args.slots,
        script_sha256=sha(Path(__file__).read_bytes()),
        batch=args.batch,
        steps=48,
        python=sys.executable,
        package=jax_orchidee.__file__,
        jax=jax.__version__,
        numpy=np.__version__,
        platform=platform.platform(),
        command=sys.argv,
        ranges=[(float(x.min()), float(x.max())) for x in data],
        shape=[list(x.shape) for x in data],
        affinity=proc.cpu_affinity(),
        direction=[0.1, 0.01, 0.1, 0.1],
        repeats=args.repeats,
        inner=args.inner,
    )

    def setup(fn, operands):
        start = perf_counter()
        executable = jax.jit(checkify.checkify(fn)).lower(*operands).compile()
        elapsed = perf_counter() - start
        print(f"compiled {fn.__name__}: {elapsed:.2f} s", flush=True)

        def call():
            err, result = executable(*operands)
            err.throw()
            return result

        start = perf_counter()
        result = jax.block_until_ready(call())
        first = perf_counter() - start
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(result))
        mem = executable.memory_analysis()
        return (
            executable,
            call,
            result,
            dict(
                compile_s=elapsed,
                first_ms=first * 1000,
                temp_bytes=mem.temp_size_in_bytes,
                argument_bytes=mem.argument_size_in_bytes,
                output_bytes=mem.output_size_in_bytes,
            ),
        )

    def compare(x, y):
        errors = []
        for a, b in zip(jax.tree.leaves(x), jax.tree.leaves(y)):
            np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-11)
            errors.append(float(np.max(np.abs(a - b))))
        return errors

    material_exe, call_m, mat, meta_m = setup(material, (data,))
    invalid = (data[0].at[0, 0, 0, args.slots - 1].set(270.0), *data[1:])
    err, _ = material_exe(invalid)
    assert "profil_froz differs across PFTs" in str(err.get()), err.get()
    rec["source_check_negative_control"] = str(err.get())
    _, call_a, advanced, meta_a = setup(advance, (data, mat))
    _, call_w, complete, meta_w = setup(whole, (data,))
    rec["control_forward_max_abs"] = compare(advanced, complete)
    first_frame = tuple(x[0] for x in data)
    direct_mat = material_one(first_frame)
    rec["control_direct_material_max_abs"] = compare(direct_mat, tuple(x[0] for x in mat))
    rec["control_direct_advance_max_abs"] = compare(advance_one(first_frame, direct_mat), tuple(x[0] for x in complete))
    rec["output_ranges_active"] = {
        name: [float(x.min()), float(x.max())]
        for name, x in (
            ("pcapa", mat[0][..., -1]),
            ("pkappa", mat[1][..., -1]),
            ("soilcap", complete[0]),
            ("soilflx", complete[1]),
            ("ptn", complete[8][..., -1]),
        )
    }
    stats = paired({"material": call_m, "advance": call_a, "whole": call_w}, args.repeats, args.inner)
    rec["forward"] = {k: {**meta, **stats[k]} for k, meta in zip(stats, (meta_m, meta_a, meta_w))}
    print("forward", [(k, round(v["median_ms"], 3)) for k, v in stats.items()], flush=True)

    def material_jvp(data, direction):
        return jax.jvp(material, (data,), (direction,))

    def advance_jvp(data, mat, direction, dmat):
        return jax.jvp(advance, (data, mat), (direction, dmat))

    def whole_jvp(data, direction):
        return jax.jvp(whole, (data,), (direction,))

    _, call_m, (mat2, dmat), meta_m = setup(material_jvp, (data, direction))
    _, call_a, advanced, meta_a = setup(advance_jvp, (data, mat2, direction, dmat))
    _, call_w, complete_jvp, meta_w = setup(whole_jvp, (data, direction))
    rec["control_jvp_max_abs"] = compare(advanced, complete_jvp)
    rec["control_jvp_primal_max_abs"] = compare(complete, complete_jvp[0])
    stats = paired({"material": call_m, "advance": call_a, "whole": call_w}, args.repeats, args.inner)
    rec["jvp"] = {k: {**meta, **stats[k]} for k, meta in zip(stats, (meta_m, meta_a, meta_w))}
    print("jvp", [(k, round(v["median_ms"], 3)) for k, v in stats.items()], flush=True)
    if args.slots == 2:
        # Compare slot 14 to slot 2 at identical synthetic boundary conditions.
        # Direct source evaluation outside all timed code.
        full, full_direction, _, _, _, material14, advance14 = build(args.batch, 14)

        def direct14(frame):
            props = material14(frame)
            return (*props, *advance14(frame, props))

        rec["slot_check"] = {}
        rec["slot_jvp_check"] = {}
        for t in (0, 12, 24, 36, 47):
            frame = tuple(a[t] for a in full)
            delta = tuple(a[t] for a in full_direction)
            full_values, full_jvp = jax.jvp(direct14, (frame,), (delta,))
            for key, reference, results in (
                ("slot_check", full_values, (*mat, *complete)),
                ("slot_jvp_check", full_jvp, (*dmat, *complete_jvp[1])),
            ):
                reduced = tuple(x[t] for x in results)
                expected = []
                for a, b in zip(reference, reduced, strict=True):
                    if a.shape != b.shape:
                        (axis,) = (i for i, (m, n) in enumerate(zip(a.shape, b.shape, strict=True)) if m != n)
                        assert a.shape[axis] == 14 and b.shape[axis] == 2
                        a = np.take(np.asarray(a), [0, 13], axis=axis)
                    expected.append(a)
                rec[key][t] = compare(tuple(expected), reduced)
    rec["peak_process_mib"] = proc.memory_info().peak_wset / 2**20
    rec["wall_s"] = perf_counter() - started
    rec["process_cpu_s"] = sum(proc.cpu_times()[:2])
    (args.output / "cost.json").write_text(json.dumps(rec, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--slots", type=int, choices=(2, 14), default=14)
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--inner", type=int, default=8)
    run(parser.parse_args())
