"""Measure conditional C3 output cost on captured site-109 trajectory, without rollout."""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from .paired_cost import paired, pin


def forward(values, template, mode):
    import jax
    import jax.numpy as jnp

    from jax_orchidee.sechiba.diffuco import diffuco_trans_co2_c3_pft_explicit

    def block(seq):
        data, light, area = jax.tree.map(lambda x: x[seq], template)

        def day(row):
            args = {**data, **{k: row[k][seq].reshape(data[k].shape) for k in row}}

            def frame(d, table, a):
                output = diffuco_trans_co2_c3_pft_explicit(**d, lai_light=table).output
                gpp = output.gpp[0, 0] / a
                if mode == "minimal":
                    return jnp.stack((gpp, output.rstruct[0, 0], output.vbeta3[0, 0]))
                if mode == "extended":
                    return jnp.stack(
                        (
                            gpp,
                            output.gsmean[0, 0],
                            output.rveget[0, 0],
                            output.rstruct[0, 0],
                            output.vbeta3[0, 0],
                            output.vbeta3pot[0, 0],
                        )
                    )
                return gpp

            return jax.vmap(frame)(args, light, area)

        return jax.vmap(day)(values)

    x = jax.lax.map(block, jnp.arange(48).reshape(-1, 12))
    return x.transpose(1, 0, 2).reshape(-1, 48) if mode == "gpp" else x.transpose(1, 0, 2, 3).reshape(16, 48, -1)


def variant(mode, tangent):
    import jax

    def run(values, template):
        def scaled(s):
            return forward(dict(values, vcmax=s * values["vcmax"]), template, mode)

        return jax.jvp(scaled, (1.0,), (1.0,)) if tangent else scaled(1.0)

    return run


def run(args):
    start_wall = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import jax.numpy as jnp
    import numpy as np

    import jax_orchidee
    from jax_orchidee.sechiba.diffuco import (
        diffuco_bare_cwrr_beta,
        diffuco_comb_explicit,
        diffuco_inter_explicit,
        diffuco_qsatt_explicit,
    )
    from jax_orchidee.sechiba.enerbil import enerbil_evapveg_pft_fluxes

    from .canopy_cost import capture, prepare
    from .delivery_capture import sha, verify
    from .interface_resolution import environment, full_year

    verify(proc.cpu_affinity() == [args.cpu] and jax.default_backend() == "cpu" and jax.config.x64_enabled, "CPU x64")
    folder = args.root / "outputs/research/monthly_coarse_graining/threshold_20261218"
    f, manifests = full_year(folder)
    env = environment({k: v[1:17] for k, v in f.items()})
    for source, target in [
        ("wspeed", "wind"),
        ("drag", "q_cdrag"),
        ("drag", "q_cdrag_pft"),
        ("store_in", "qsintveg"),
        ("capacity", "qsintmax"),
    ]:
        env[target] = f[source][1:17]

    # PFT zero is bare soil. Pad to preserve diffuco_inter's PFT indexing.
    def grid(k):
        return jnp.asarray(f[k][1:17].ravel())

    def pft(x):
        return jnp.stack((jnp.zeros_like(x), x), axis=1)

    # orchestration.py:6950 reads the ENTRY previous_state for this frame.
    qsat = diffuco_qsatt_explicit(temp_sol=grid("surface_temp"), pb=grid("pb"))
    inter = diffuco_inter_explicit(
        qair=grid("qair"),
        qsatt=qsat,
        rau=grid("rho"),
        u=grid("wspeed"),
        v=jnp.zeros_like(qsat),
        q_cdrag=grid("drag"),
        q_cdrag_pft=pft(grid("drag")),
        humrel=pft(grid("humrel")),
        veget=pft(grid("veget")),
        qsintveg=pft(grid("store_in")),
        qsintmax=pft(grid("capacity")),
        rstruct=pft(grid("resistance")),
        ok_laidev=jnp.array([False, False]),
        dt_sechiba=1800.0,
    )
    env["vbeta23"] = np.asarray(inter.vbeta23[:, 1]).reshape(16, 48)
    frames, _, _, _, template_sha = capture(args.root)
    inputs = jax.device_put((env, prepare(frames)))
    jax.block_until_ready(inputs)
    compiled, meta, outputs = {}, {}, {}
    for tangent in (False, True):
        for mode in ("gpp", "minimal", "extended"):
            name = mode + ("_jvp" if tangent else "")
            start = time.perf_counter()
            exe = jax.jit(variant(mode, tangent)).lower(*inputs).compile()
            meta[name] = {
                "compile_s": time.perf_counter() - start,
                "temp_bytes": exe.memory_analysis().temp_size_in_bytes,
            }
            compiled[name] = lambda exe=exe: exe(*inputs)
            outputs[name] = jax.block_until_ready(compiled[name]())
            jax.block_until_ready(compiled[name]())
    base = np.asarray(outputs["gpp"])
    ext = np.asarray(outputs["extended"])
    np.testing.assert_allclose(base, ext[:, :, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(outputs["minimal"], ext[:, :, [0, 3, 4]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        outputs["minimal_jvp"][1], outputs["extended_jvp"][1][:, :, [0, 3, 4]], rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(base, f["gpp"][1:17], rtol=0, atol=1e-10)
    np.testing.assert_allclose(outputs["gpp_jvp"][0], outputs["extended_jvp"][0][:, :, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(outputs["gpp_jvp"][1], outputs["extended_jvp"][1][:, :, 0], rtol=1e-10, atol=1e-12)
    verify(np.isfinite(ext).all() and all(np.isfinite(np.asarray(x)).all() for x in outputs["extended_jvp"]), "finite")
    # Conditional check only: the captured solution for qsol_sat_new is external.
    # Assume a warm snow-free, unflooded surface. Check against both recorded
    # vapor components rather than estimating unknown coefficients from them.
    zeros = jnp.zeros_like(qsat)
    vegmax = pft(grid("veget_max"))
    beta3 = pft(jnp.asarray(ext[:, :, 4].ravel()))
    bare = diffuco_bare_cwrr_beta(grid("limit"), inter.vbeta2, beta3, vegmax)
    combo = diffuco_comb_explicit(
        humrel=pft(grid("humrel")),
        qair=grid("qair"),
        temp_air=grid("t2m"),
        qsatt=qsat,
        veget=pft(grid("veget")),
        veget_max=vegmax,
        lai=pft(grid("lai")),
        tot_bare_soil=1 - grid("veget"),
        vbeta1=zeros,
        vbeta2=inter.vbeta2,
        vbeta3=beta3,
        vbeta4=bare.vbeta4,
        vbeta4_pft=bare.vbeta4_pft,
        qsintmax=pft(grid("capacity")),
    )
    evap = enerbil_evapveg_pft_fluxes(
        vbeta1=combo.vbeta1,
        vbeta2=combo.vbeta2,
        vbeta3=combo.vbeta3,
        vbeta3pot=pft(jnp.asarray(ext[:, :, 5].ravel())),
        vbeta4_pft=combo.vbeta4_pft,
        vbeta5=zeros,
        veget_max=vegmax,
        rau=grid("rho"),
        u=grid("wspeed"),
        v=zeros,
        q_cdrag=grid("drag"),
        qair=grid("qair"),
        qsol_sat_new=grid("qsat_new"),
        ok_laidev=jnp.array([False, False]),
        dt_sechiba=1800.0,
    )
    checks = {}
    for name, y, target in (
        ("transpir", evap.transpir[:, 1], grid("transpir")),
        ("wet", evap.vevapwet[:, 1], grid("wet")),
        ("rstruct_next", ext[:, :, 3].ravel(), f["resistance"].ravel()[49 : 49 + 16 * 48]),
    ):
        diff = np.asarray(y) - np.asarray(target)
        checks[name] = dict(
            peak=float(abs(diff).max()),
            relative_l2=float(np.linalg.norm(diff) / np.linalg.norm(target)),
            peak_index=int(abs(diff).argmax()),
            count_gt_1e_9=int((abs(diff) > 1e-9).sum()),
        )
    print(checks, flush=True)
    times = paired(compiled, args.repeats, args.inner)
    args.output.mkdir(parents=True, exist_ok=False)
    archive = folder / "recorded/frames_365.npz"
    result = dict(
        command=sys.argv,
        python=sys.executable,
        package=jax_orchidee.__file__,
        platform=platform.platform(),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        cpu=args.cpu,
        affinity=proc.cpu_affinity(),
        jax=jax.__version__,
        numpy=np.__version__,
        template_sha256=template_sha,
        frames_sha256=sha(archive.read_bytes()),
        script_sha256=sha(Path(__file__).read_bytes()),
        checkpoint=manifests["recorded"]["checkpoint"],
        days="2002-01-02 through 2002-01-17",
        clocks=[int(f["istp"][1, 0]), int(f["istp"][16, -1])],
        names=["gpp_per_area", "gsmean", "rveget", "rstruct", "vbeta3", "vbeta3pot"],
        max_gpp_recorded_gap=float(np.max(np.abs(base - f["gpp"][1:17]))),
        gpp_sum=float(base.sum()),
        jvp_gpp_sum=float(np.asarray(outputs["gpp_jvp"][1]).sum()),
        recorded_transpir_sum=float(f["transpir"][1:17].sum()),
        output_min=ext.min(axis=(0, 1)).tolist(),
        output_max=ext.max(axis=(0, 1)).tolist(),
        checks=checks,
        meta=meta,
        timings=times,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        wall_s=time.perf_counter() - start_wall,
    )
    (args.output / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v["median_ms"] for k, v in times.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--inner", type=int, default=6)
    run(parser.parse_args())
