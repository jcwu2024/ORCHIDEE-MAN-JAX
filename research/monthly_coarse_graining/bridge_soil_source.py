"""Audit the diagnostic identities of two archived training sites; no time integration."""

import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_read, bridge_trace, shared_data, water_ledger
from . import bridge_swap as b
from .compact_audit import read_json
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITES = ("021.0-111.0", "249.0-111.0")
SOURCES = tuple(dict.fromkeys(bridge_trace.SOURCES + ("bridge_read", "bridge_swap", "bridge_soil_source")))


def diagnostics(mc, end_roots, config):
    """Use the production diagnostics, with the already updated roots and no second root update."""
    import jax.numpy as jnp

    from jax_orchidee.sechiba import hydrol as hy

    njsc = jnp.array([2])
    mcl = hy.hydrol_mc_to_mcl(mc, jnp.zeros_like(mc), hy.USDA_MCR[1])[0]
    layer = hy.hydrol_soil_layer_diagnostics(mc=mc, mcl=mcl, dz_mm=config.dz, njsc=njsc)
    roots = jnp.stack((jnp.zeros_like(end_roots), end_roots))[None]
    stress = hy.hydrol_water_stress_diagnostics(
        layer=layer,
        nroot=roots,
        vegetmax_soil_tile=jnp.array([[0.0, 1.0]], dtype=mc.dtype),
        is_under_mcr=jnp.array([False]),
        njsc=njsc,
        soil_tile_index=4,
        dyn_nroot_larix=False,
    )
    one = jnp.ones((1, 1), dtype=mc.dtype)
    agg = hy.hydrol_soilmoist_aggregates(
        mc=mc[None, :, None], mcl=mcl[None, :, None], soiltile=one, vegtot=one[:, 0], dz_mm=config.dz
    )
    shum = hy.hydrol_shumdiag(
        mc=mc[None, :, None],
        soil_wet_ns=stress.soil_wet_ns[..., None],
        soilmoist=agg.soilmoist,
        soiltile=one,
        dh_mm=config.dh,
        dz_mm=config.dz,
        njsc=njsc,
    )
    return dict(
        shumdiag=shum.shumdiag[0],
        humrel=stress.humrelv[0, 1],
        growth=stress.vegstressv[0, 1],
        us=stress.us[0, 1],
        layer_above_wilt=layer.sm[0] - layer.smw_tmp[0],
        mcl=mcl,
    )


def analyze(z, result, initial, year, dz):
    mc, roots = z["moisture"], z["roots"]
    verify(
        mc.shape == roots.shape == (2190, 11)
        and np.isfinite(mc).all()
        and np.all(mc > 0)
        and np.all(mc <= 0.41 + 1e-12),
        "archived mc domain",
    )
    np.testing.assert_array_equal(roots[:, 0], 0.0)
    np.testing.assert_allclose(roots.sum(axis=1), 1, atol=1e-10, rtol=0)
    verify(np.all(roots >= 0), "root support")
    np.testing.assert_array_equal(z["humrel"][0, 0], initial.fast.humrel)
    np.testing.assert_array_equal(z["humrel"][1:, 0], z["next_humrel"][:-1])
    yearly_root = np.asarray(initial.fast.soil.soil.roots)
    entering_end = np.vstack((yearly_root, roots[:-1]))
    old_support = entering_end > 0
    allowed = np.where(year[:, None], yearly_root[None, :] > 0, old_support)
    newly_supported = (roots > 0) & ~old_support
    verify(not ((roots > 0) & ~allowed).any(), "root support before next day")
    reference = dict(shumdiag=z["shumdiag"][:, -1], humrel=z["next_humrel"], growth=z["growth"][:, -1], us=z["us"])
    checks = {k: b.compare(v, result[k]) for k, v in reference.items()}
    gates = {}
    for k, v in reference.items():
        y = result[k]
        gates[k + "_positive"] = b.compare(v > 0, y > 0)
        if k in ("shumdiag", "growth"):
            gates[k + "_full"] = b.compare(v == 1.0, y == 1.0)
    gates["humrel_C3"] = b.compare(reference["humrel"] > 1e-8, result["humrel"] > 1e-8)
    below = mc < 0.057
    delta = 0.057 - mc
    threshold = 1e-8 * float(dz[1]) / (2 * 2.0 * 1000)
    strong = delta.min(axis=1) > threshold
    spread = np.ptp(mc[strong], axis=1)
    return dict(
        checks=checks,
        gates=gates,
        mc_min=float(mc.min()),
        mc_max=float(mc.max()),
        below_nodes=int(below.sum()),
        below_days=int(below.any(axis=1).sum()),
        all_below_days=int(below.all(axis=1).sum()),
        inferred_strong_deficit_days=int(strong.sum()),
        deficit_spread_max=float(spread.max(initial=0)),
        inferred_threshold=threshold,
        strong_deficit_nonzero_shumdiag=int((reference["shumdiag"][strong] > 0).sum()),
        strong_deficit_nonzero_humrel=int((reference["humrel"][strong] > 0).sum()),
        strong_deficit_nonzero_growth=int((reference["growth"][strong] > 0).sum()),
        strong_deficit_nonzero_us=int((reference["us"][strong] > 0).sum()),
        mc_liquid_max_abs=float(np.abs(result["mcl"] - mc).max()),
        zero_integrated_wilt=int((result["layer_above_wilt"] == 0).sum()),
        root_top_zero=True,
        root_sum_max_abs=float(np.abs(roots.sum(axis=1) - 1).max()),
        root_reactivated_year=int(newly_supported[year].sum()),
        root_reactivated_other=int(newly_supported[~year].sum()),
        source_h_entry_seams=len(mc) - 1,
        source_year_seams=int(year.sum()) - 1,
        roots_range=[float(roots.min()), float(roots.max())],
        us_range=[float(z["us"].min()), float(z["us"].max())],
        h_range=[float(z["next_humrel"].min()), float(z["next_humrel"].max())],
        growth_range=[float(z["growth"][:, -1].min()), float(z["growth"][:, -1].max())],
        store_range=[float(z["store"].min()), float(z["store"].max())],
    )


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    verify(args.cpu == 18 and all(os.getenv(k) == v for k, v in b.training_replay.ENV.items()), "single CPU18 x64")
    bridge_trace.batch_parents.check_runtime(args, ids)
    import jax

    dataset = bridge_trace.inputs(args.root, ident)
    traces = {}
    for seed in b.SEEDS:
        folder = args.trace / "extended" / str(seed)
        r, digest = bridge_read.trace_receipt(folder, ident, dataset, "extended", seed, False)
        traces[seed] = (folder, r, digest)
    source_files = (
        "fortran_source/ORCHIDEE/src_sechiba/hydrol.f90",
        "fortran_source/ORCHIDEE/src_parameters/constantes_soil_var.f90",
        "fortran_source/ORCHIDEE/src_sechiba/diffuco.f90",
        "fortran_source/ORCHIDEE/src_sechiba/sechiba.f90",
    )
    file_hashes = {key: hashlib.sha256((args.root / key).read_bytes()).hexdigest() for key in source_files}
    jax_source = Path("jax_orchidee/sechiba/hydrol.py")
    report = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        physical_sources=file_hashes,
        hydrol_py=sha(jax_source.read_bytes()),
        selection=dataset.evidence,
        B3={seed: t[2] for seed, t in traces.items()},
        sites={},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    fn = jax.jit(jax.vmap(diagnostics, in_axes=(0, 0, None)))
    for site in SITES:
        case = dataset.case(site, 6)
        _, _, labels, row = dataset.paths[(site, 6)]
        year = np.asarray(case.days.new_year)
        np.testing.assert_array_equal(year, np.arange(2190) % 365 == 0)
        tickets = {
            seed: read_json(folder / site / "site.json", r["receipts"][site]) for seed, (folder, r, _) in traces.items()
        }
        verify(
            all(
                t["site"] == site
                and t["case"] == row["case"]
                and t["report"] == row["report"]
                and t["reference"] == row["arms"]
                for t in tickets.values()
            ),
            "B3 training ticket",
        )
        result = dict(
            source=row,
            grid_dz=np.asarray(case.site.water.dz).tolist(),
            grid_dh=np.asarray(case.site.water.dh).tolist(),
            nodal_weights=np.asarray(water_ledger.weights(case.site.water.dz)).tolist(),
            arms={},
        )
        weights = np.asarray(result["nodal_weights"])
        for arm in b.ARMS:
            params, z = shared_data.reference(labels, row, case, arm)
            verify(all(t["arms"][arm]["status"] == "ok" for t in tickets.values()), "B3 completed arm")
            for t in tickets.values():
                np.testing.assert_array_equal(params, t["arms"][arm]["params"])
            np.testing.assert_array_equal(z["clock"], case.days.end_clock)
            actual = jax.device_get(fn(z["moisture"], z["roots"], case.site.water))
            result["arms"][arm] = analyze(z, actual, case.state, year, case.site.water.dz)
            # A storage-column representation is algebraically equivalent but
            # its actual multiply/divide conversion can change hard zero gates.
            mc = z["moisture"]
            volumes = mc * weights
            roundtrip = volumes / weights
            from_volume = jax.device_get(fn(roundtrip, z["roots"], case.site.water))
            converted = analyze(z, from_volume, case.state, year, case.site.water.dz)
            result["arms"][arm]["volume_roundtrip"] = dict(
                mc=b.compare(mc, roundtrip),
                node_wilt=b.compare(mc > 0.057, roundtrip > 0.057),
                checks=converted["checks"],
                gates=converted["gates"],
            )
            print(
                site,
                arm,
                "nodal",
                {k: v["mismatch"] for k, v in result["arms"][arm]["gates"].items()},
                "volume",
                {k: v["mismatch"] for k, v in converted["gates"].items()},
                flush=True,
            )
            verify(proc.memory_info().peak_wset < 1.2 * 2**30, "resource ceiling")
        report["sites"][site] = result
        report.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", report)
    verify(report["source"] == scripts(SOURCES), "unchanged diagnostic code")
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), sites=2, arms=10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "trace", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=18)
    run(parser.parse_args())
