"""Read the actual writer and reader of 319's liquid switch from the checked k9529 restart.

Standalone on a free test core. Does not feed an observed or perturbed value back.
Use the paired windows separately for Full JAX, which lacks this internal tap.
"""

import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from jax_orchidee.sechiba import hydrol as hy
from research.compact_physics import activity, phase_scan
from research.compact_physics.winter import after, forcing, grain, midday, run
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining.delivery_capture import sha, verify

SOURCE = after.SOURCE / "snow319-04"
RAW = phase_scan.interval


@contextmanager
def writer():
    """Record values inside one scan iteration without escaping a tracer."""
    tap = {}
    refreeze = hy.explicitsnow_melt_refrz_step
    liquid = hy.snow3lliq_explicit
    growth = hy.explicitsnow_grain_step

    def first(heat, rho, dz, temp, *extra, **kw):
        v = liquid(heat, rho, dz, temp, *extra, **kw)
        tap.update(
            transferred=heat[0], diagnosed=v[0], diagnosis_temp=temp[0], transferred_dz=dz[0], transferred_rho=rho[0]
        )
        return v

    def write(**v):
        res = refreeze(**v)
        tap.update({"pre_" + k: a[0] for k, a in v.items() if k != "dt_sechiba"})
        tap.update(
            post_liq=res.snowliq[0],
            post_temp=res.snowtemp[0],
            post_rho=res.snowrho[0],
            post_dz=res.snowdz[0],
            post_q=res.refreeze_mass_by_layer[0],
        )
        return res

    def read(**v):
        res = growth(**v)
        tap.update(read_liq=v["snowliq"][0], read_grain=v["snowgrain"][0], theta=res.ztheta[0])
        return res

    with (
        patch.object(hy, "snow3lliq_explicit", first),
        patch.object(hy, "explicitsnow_melt_refrz_step", write),
        patch.object(hy, "explicitsnow_grain_step", read),
    ):
        yield tap


def watched(*args, **kwargs):
    with writer() as tap:
        end, (flux, ledger, ice, stats, trace) = RAW(*args, **kwargs)
    return end, (flux, ledger, ice, stats, dict(trace, tap=tap))


def observe(*args):
    with patch.object(phase_scan, "interval", watched):
        return grain.propagate(*args)


def standalone(inputs):
    out = hy.explicitsnow_melt_refrz_step(**inputs)
    return dict(
        post_liq=out.snowliq,
        post_temp=out.snowtemp,
        post_rho=out.snowrho,
        post_dz=out.snowdz,
        post_q=out.refreeze_mass_by_layer,
    )


def run_trace(path, start, days, log):
    manifest = (SOURCE / "run.json").read_bytes()
    verify(
        SOURCE.resolve() == SOURCE and sha(manifest) == (SOURCE / "receipt").read_text().strip() == grain.PIN, "anchor"
    )
    m = json.loads(manifest)
    verify(m["input"] == log["input"] and m["ctrl_exact"] and m["finished"] and not m["release"], "forcing")
    log.update(anchor=grain.PIN, code=m["code"], diagnostic=True, release=False)

    def load(k):
        return pkg.read_npz(SOURCE / (k + ".npz"), m["files"][k])

    x = load("window")
    site = start["site"]._replace(snow=dict(start["site"].snow, optics=start["optics"]))
    state, _ = midday.decode(load("snow-" + str(grain.CUT)), grain.CUT, activity.origin(site, start["column"]))
    select = np.unravel_index(np.arange(grain.CUT, grain.STOP), days.precip_snow.shape)
    air = jax.tree.map(lambda v: v[select], days.air)
    clocks = np.arange(grain.CUT + 1, grain.STOP + 1, dtype=np.int64)
    ix = np.searchsorted(x["clock"], clocks)
    np.testing.assert_array_equal(x["clock"][ix], clocks)
    args = jax.device_put((site, state, air, days.precip_snow[select], clocks, np.float64(0.0)))
    kernel = physical.Kernels(log.setdefault("compact", dict(njsc=int(site.heat.njsc[0]))))

    def one(key, fn):
        end, y = kernel(key, fn, args)
        verify(int(end.clock) == grain.STOP, "clock")
        return pkg.flatten(dict(end=end, **y))

    base = one("base", grain.propagate)
    tap = one("tap", observe)
    log["zero"] = control.delta(base, one("base", grain.propagate))
    log["repeat"] = control.delta(tap, one("tap", observe))
    log["observe"] = control.delta(base, {k: tap[k] for k in base})
    ref = {k: x[k[6:]][ix] for k in base if k.startswith("trace.") and k[6:] in x}
    log["continuous"] = control.delta(ref, {k: base[k] for k in ref})
    fields = {k.removeprefix("trace.tap."): a for k, a in tap.items() if k.startswith("trace.tap.")}
    inputs = {k[4:]: a for k, a in fields.items() if k.startswith("pre_")}
    test = jax.jit(standalone)
    single = pkg.flatten(test(inputs))
    log["separate"] = control.delta({k: fields[k] for k in single}, single)
    log["separate_zero"] = control.delta(single, pkg.flatten(test(inputs)))
    verify(all(not log[k]["bits_different"] for k in ("zero", "repeat", "separate_zero")), "non-repeatable")
    arrays = dict(clock=clocks, **fields, **{"single_" + k: v for k, v in single.items()})
    for key in ("snowliq", "snowgrain", "snowtemp", "snowheat", "percolation", "vevapsno", "excess", "melt_by_layer"):
        arrays[key] = tap["trace." + key]
    with path.open("xb") as f:
        np.savez(f, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        verify(not control.delta(arrays, dict(saved))["bits_different"], "readback")
    log["data"] = sha(path.read_bytes())
    for key in ("zero", "repeat", "observe", "continuous", "separate", "separate_zero"):
        print(key, {k: v for k, v in log[key].items() if k != "changed"})
    for i in np.flatnonzero((clocks >= 9536) & (clocks <= 9541)):
        print(
            clocks[i],
            *[
                float(arrays[k][i, 0])
                for k in (
                    "diagnosed",
                    "pre_snowtemp",
                    "pre_snowliq",
                    "post_liq",
                    "read_liq",
                    "theta",
                    "snowgrain",
                    "single_post_liq",
                )
            ],
        )


if __name__ == "__main__":
    report = dict(input={}, script=sha(Path(__file__).read_bytes()))
    dest = Path(sys.argv[1])
    verify(dest.resolve() == dest and dest.is_dir() and not any(dest.iterdir()), "output")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        with forcing.bind("snow319", Path(tmp), report["input"], years=1) as (start, days, _):
            run_trace(dest / "trace.npz", start, days, report)
    with (dest / "trace.json").open("xb") as fp:
        fp.write(run.encode(report))
