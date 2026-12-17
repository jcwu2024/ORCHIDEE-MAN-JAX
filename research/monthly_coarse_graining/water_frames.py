"""Timing and input swaps on five JAX and two native days without integration."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .canopy_cost import at_frame, capture, prepare
from .paired_cost import pin


def group_mean(values, width):
    """Preserve the daily mean while modifying temporal detail."""
    import numpy as np

    values = np.asarray(values)
    if width <= 0 or not values.size or values.shape[-1] % width:
        raise ValueError("incomplete block")
    return np.repeat(values.reshape(-1, width).mean(1), width).reshape(values.shape)


def load_frames(path, year, day, keys):
    import numpy as np

    from jax_orchidee.sechiba.enerbil import qsat_moisture_qsatcalc

    from .audit_v6 import require

    start = ((year - 1961) * 365 + day - 1) * 48 + 1
    frames, reference, air = [], [], []
    with np.load(path, allow_pickle=False) as z:
        for k in range(start, start + 48):
            diff = f"k{k}.diff.actual."
            trans = diff + "trans_co2_inputs."
            require(int(z[diff + "pft_index"]) == 13, "PFT14")
            data = {}
            for key in keys:
                if key in ("q_cdrag", "q_cdrag_pft", "vbeta23"):
                    data[key] = z[f"k{k}.c3.actual_from_predecessors." + key]
                elif key in ("humrel", "veget", "veget_max", "lai", "qsintveg", "qsintmax"):
                    data[key] = z[diff + key][:, 13]
                elif key != "qsatt":
                    data[key] = z[trans + key]
            frames.append(
                dict(
                    c3_inputs=data,
                    lai_light={key: z[trans + "lai_light." + key] for key in ("light", "laitab")},
                    veget_cov_max=1.0,
                )
            )
            reference.append(z[f"k{k}.c3.return.gpp"][0, 0])
            air.append(z[diff + "qair"][0])
    temp, pres = [np.array([r["c3_inputs"][key][0] for r in frames]) for key in ("t2m", "pb")]
    sat = np.asarray(qsat_moisture_qsatcalc(temp, pres))
    for row, val in zip(frames, sat, strict=True):
        row["c3_inputs"]["qsatt"] = np.array([val])
    return frames, np.array(reference), np.array(air)


def native_day(path, frames, year, day):
    """Use native observations for GPP operands. Keep the same site's C3 constants."""
    import numpy as np

    from .audit_v6 import require

    start = ((year - 1961) * 365 + day - 1) * 48
    rows = json.loads(path.read_bytes())["records"]
    records = {
        k: {r["k"]: r for r in rows[k]} for k in ("DIFF_IN", "DIFF_OUT", "C3_PRE", "HY_OUT", "ACC_IN", "ACC_OUT")
    }
    out, air, ref, stress, writes = [], [], [], [], []
    for k, frame in enumerate(frames, start + 1):
        trace = records["DIFF_IN"][k]
        hyd = records["HY_OUT"][k]
        np.testing.assert_equal(hyd["vegstress"], records["ACC_IN"][k]["humrel"])
        np.testing.assert_equal(records["HY_OUT"][k - 1]["humrel"], trace["humrel"])
        data = frame["c3_inputs"].copy()
        for key in ("t2m", "pb"):
            np.testing.assert_allclose(data[key], trace[key], atol=1e-7, rtol=0)
        for key in ("swdown", "temp_growth", "qsurf", "veget", "veget_max", "lai", "humrel"):
            data[key] = np.array([trace[key]])
        for key in ("control_salinity", "control_inudate"):
            data[key] = np.array([records["C3_PRE"][k][key]])
        data.update(vcmax=np.array(trace["assim_param"]), ca=np.array([trace["ccanopy"]]))
        out.append(dict(frame, c3_inputs=data))
        air.append(trace["qair"])
        ref.append(records["DIFF_OUT"][k]["gpp"])
        stress.append(hyd["vegstress"])
        writes.append(hyd["humrel"])
    mean = np.mean(stress)
    require(abs(records["ACC_OUT"][start + 48]["humrel_daily"] - mean) < 1e-12, "daily slow stress")
    return out, np.array(ref), np.array(air), dict(slow_mean=np.full(48, mean), write_mean=np.full(48, np.mean(writes)))


def run(args):
    proc = pin(args.cpu)
    import jax
    import jax.numpy as jnp
    import numpy as np

    from .audit_v6 import digest, require, write_csv

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "cpu")
    frames, _, _, _, template_sha = capture(args.root)
    keys = tuple(frames[0]["c3_inputs"])

    def evaluate(data, light, area):
        # A common multiplier of effective Vcmax, with ARJV and water fixed.
        def gpp(scale):
            return at_frame(data, light, area, data["lai"][0], data["vcmax"][0] * scale)[0]

        y, slope = jax.jvp(gpp, (1.0,), (1.0,))
        return y, slope, (gpp(1.00001) - gpp(0.99999)) / 2e-5, gpp(1.1) - y

    calc = jax.jit(jax.vmap(evaluate))
    base = args.root / "outputs/reviews/main-physics-20261210/root-supply-parity"
    sample = [(263, 1990, d, base / f"263/d{d:03d}/actual-step-arrays.npz") for d in (60, 128, 246, 359)]
    sample.append((273, 1995, 116, base / "273/actual-with-hydrol.npz"))
    summaries, meta, blocks = [], [], []
    start = perf_counter()
    cases_to_read = [("jax", item) for item in sample]
    cases_to_read.extend(("native", item) for item in sample if item[2] in (359, 116))
    for tag, (site, year, day, path) in cases_to_read:
        frames, ref, air = load_frames(path, year, day, keys)
        extra = {}
        if tag == "native":
            path = base / f"native-control/readback/{site}-observations.json"
            frames, ref, air, extra = native_day(path, frames, year, day)
        data, light, area = prepare(frames)
        w = np.asarray(data["humrel"])[:, 0]
        q = np.asarray(data["qsurf"])[:, 0]
        lag = np.r_[q[0], air[:-1]]
        sw = np.asarray(data["swdown"])[:, 0]
        for i in range(0, 48, 12):
            part = slice(i, i + 12)
            lit = sw[part] > 0
            blocks.append(
                dict(
                    source=tag,
                    site=site,
                    year=year,
                    day=day,
                    first_slot=i + 1,
                    lit=lit.sum(),
                    water=w[part].sum(),
                    lit_water=w[part][lit].sum(),
                    lit_wet=(w[part][lit] > 0).sum(),
                    sw_mean=sw[part].mean(),
                    gpp=ref[part].sum(),
                )
            )
        cases = {"exact": (w, q), "air": (w, lag)}
        for width in (48, 12, 6, 2):
            cases[f"mean{width}"] = (group_mean(w, width), q)
            cases[f"mean{width}_air"] = (group_mean(w, width), lag)
        cases.update({k: (v, q) for k, v in extra.items()})
        for name, (water, humidity) in cases.items():
            points = dict(data, humrel=jnp.asarray(water[:, None]), qsurf=jnp.asarray(humidity[:, None]))
            y, slope, fd, delta = np.asarray(calc(points, light, area))
            require(np.isfinite([y, slope, fd, delta]).all(), "GPP and response")
            if name == "exact":
                np.testing.assert_allclose(y, ref, atol=1e-10, rtol=0)
                base_slope, base_delta = slope.sum(), delta.sum()
            summaries.append(
                dict(
                    source=tag,
                    site=site,
                    year=year,
                    day=day,
                    case=name,
                    actual=ref.sum(),
                    estimate=y.sum(),
                    water_mean=water.mean(),
                    slope=slope.sum(),
                    slope_gap=slope.sum() - base_slope,
                    fd_max=abs(fd - slope).max(),
                    plus10=delta.sum(),
                    plus10_gap=delta.sum() - base_delta,
                    gap=y.sum() - ref.sum(),
                    abs_frames=abs(y - ref).sum(),
                    worst_frame=abs(y - ref).max(),
                    water_min=w.min(),
                    water_max=w.max(),
                    q_max_gap=abs(q - lag).max(),
                    light_frames=int((np.asarray(data["swdown"]) > 0).sum()),
                )
            )
        meta.append(dict(source=str(path.relative_to(args.root)), sha256=digest(path.read_bytes())))
        print(
            tag,
            site,
            day,
            round(float(ref.sum()), 5),
            [round(float(x["gap"]), 5) for x in summaries[-len(cases) :]],
            flush=True,
        )
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "frames.csv", summaries)
    write_csv(args.output / "blocks.csv", blocks)
    info = dict(
        sources=meta,
        template_sha=template_sha,
        cpu=args.cpu,
        jax=jax.__version__,
        numpy=np.__version__,
        elapsed_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "meta.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    run(parser.parse_args())
