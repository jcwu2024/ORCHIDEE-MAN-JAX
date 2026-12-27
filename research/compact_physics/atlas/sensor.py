"""Distinguish root support from limited water at matched drought clocks. No feedback."""

from pathlib import Path

import jax
import numpy as np

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, transition
from . import binding, inlet, source
from .dry_native import SITES, WINDOWS


def shortage(mc0, dz2):
    """Invert the last, uniform deficit for a single active 2 m mineral tile.

    hydrol_soil_smooth_under_mcr, 7720-7754. For a top deficit,
    mc(1) is first raised to residual, then all nodes lose excess * dz(2)/4000.
    Record uncertain flags near the boundary. This is a diagnostic only.
    """
    residual = float(hy.USDA_MCR[1])
    verify(dz2 > 0 and np.isfinite(mc0).all(), "surface water")
    estimate = np.maximum(residual - mc0, 0.0) * 4000 / dz2
    gap = estimate - 1e-8
    return estimate, gap > 0, abs(gap) <= 16 * np.spacing(residual) * 4000 / dz2


def evaluate(site, mc, liquid, roots, flag):
    """Compare the same retained kernel on actual inlets to independently recorded outputs."""

    def one(total, fluid, weights, under):
        layer = hy.hydrol_soil_layer_diagnostics(mc=total, mcl=fluid, dz_mm=site.water.dz, njsc=site.heat.njsc)
        h, _, _ = transition.diagnostics(site, total, fluid, weights, under)
        return dict(surplus=(layer.sm - layer.smw_tmp)[0], roots=h.nroot[0, 1], us=h.us[0, 1], humrel=h.humrelv[0, 1])

    return jax.vmap(one)(mc, liquid, roots, flag)


def reconstruct(site, source):
    """The incoming water supply at clock i uses liquid water at i-1 and roots at i-2."""
    mc = source["moisture"][1:-1]
    liquid = source["liquid"][1:-1]
    roots = source["roots"][:-2]
    supplied = source["humrel"][2:]
    np.testing.assert_allclose(source["us"][1:-1].sum(axis=1), supplied, rtol=1e-14, atol=1e-14)
    excess, inferred, uncertain = shortage(mc[:, 0], float(site.water.dz[1]))
    flag = source["under"][1:-1]
    measured = source["excess"][1:-1]
    np.testing.assert_array_equal(flag, measured > 1e-8)
    x = jax.device_get(jax.jit(evaluate)(site, mc, liquid, roots, flag))
    diffs = {
        k: np.abs(x[k] - v)
        for k, v in dict(roots=source["roots"][1:-1], us=source["us"][1:-1], humrel=supplied).items()
    }
    summary = dict(
        uncertain=int(uncertain.sum()),
        inferred_mismatch=int(np.sum(flag != inferred)),
        inversion_error=float(abs(excess - measured).max()),
        flagged=int(flag.sum()),
        max_error={k: float(np.max(d)) for k, d in diffs.items()},
        support_mismatch=int(np.sum((x["roots"] > 0) != (source["roots"][1:-1] > 0))),
        gate_mismatch=int(np.sum((x["humrel"] > 1e-8) != (supplied > 1e-8))),
    )
    return dict(
        **x,
        excess=measured,
        inferred_excess=excess,
        inferred_under=inferred,
        under=flag,
        uncertain=uncertain,
        entry_roots=roots,
        supplied=supplied,
        observed_us=source["us"][1:-1],
        observed_roots=source["roots"][1:-1],
    ), summary


def read_pair(args, record):
    name, pin = args.candidate
    base = args.root / source.OUT
    s = args.case
    verify(Path(name).name == name and name.startswith("dry-" + s + "-"), "dry case")
    r = store.sealed(base / name, pin)[0]
    tag, token = r["native"]
    verify(Path(tag).name == tag and tag.startswith("dry_native-" + s + "-"), "native dry case")
    ref = store.sealed(base / tag, token)[0]
    verify(
        r["site"] == ref["site"] == s
        and (s, r["year"]) in WINDOWS
        and r["year"] == ref["year"]
        and r["identity"] == ref["identity"]
        and r["runtime"] == ref["runtime"] == record["runtime"]
        and not (
            r["daily"]["bits_different"]
            or r["half"]["bits_different"]
            or ref["control"]["bits_different"]
            or ref["delta"]["bits_different"]
        ),
        "different event",
    )
    case = binding.Bound(args.root, s, ref["reference"])
    case.annotate(record)
    verify(
        case.identity == r["identity"]
        and case.weather["njsc"] == 2
        and case.flags["dyn_nroot_larix"]
        and not case.flags["NEW_WATSTRESS"]
        and case.controls["maximum_depth_m"] == 2,
        "USDA2 dynamic roots",
    )
    native = pkg.read_npz(base / tag / "trace.npz", ref["trace"])
    observed = pkg.read_npz(base / name / "unified.npz", r["trace"])
    for x in (native, observed):
        inlet.warm(x)
    return case, r, native, observed


def run(args, record):
    case, r, full, compact = read_pair(args, record)
    np.testing.assert_array_equal(full["clock"], compact["clock"])
    tiles = full["tile_liquid"]
    np.testing.assert_array_equal(tiles[:, :, 3], full["liquid"])
    verify(tiles.shape[:2] == (len(full["clock"]), 11), "tile dimensions")
    others = np.delete(tiles, 3, axis=2)
    site = case.start["site"]
    record.update(
        site=case.site,
        identity=case.identity,
        window=args.candidate,
        year=r["year"],
        diagnostic=True,
        usable_for_restart=False,
        unoccupied_max_liquid=float(np.abs(others).max()),
        first_clock=int(full["clock"][2]),
        last_clock=int(full["clock"][-1]),
        checks={},
    )
    stored = {"clock": full["clock"][2:]}
    for tag, x in (("native", full), ("unified", compact)):
        values, summary = reconstruct(site, x)
        record["checks"][tag] = summary
        stored.update({tag + "_" + name: v for name, v in values.items()})
    record["events"] = {}

    def first(mask):
        times = stored["clock"][mask]
        return dict(count=len(times), first=int(times[0]) if len(times) else None)

    for field, lower in (
        ("observed_roots", 0.0),
        ("entry_roots", 0.0),
        ("observed_us", 0.0),
        ("surplus", 0.0),
        ("under", 0.0),
        ("supplied", 1e-8),
    ):
        diff = (stored["native_" + field] > lower) != (stored["unified_" + field] > lower)
        record["events"][field] = first(diff if diff.ndim == 1 else diff.any(axis=1))
    record["events"]["gpp_nonzero"] = first((full["gpp"][2:] != 0) != (compact["gpp"][2:] != 0))
    record["results"] = store.saved(args.output / "layers.npz", stored)
    case.db.finish()
    print(args.case, r["year"], record["checks"], record["events"])


if __name__ == "__main__":
    experiment.execute(run, cases=SITES, candidate=True)
