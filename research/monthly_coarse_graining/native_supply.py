"""Annual timing interventions on 263 native water with two fixed canopy histories."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from .canopy_cost import capture, prepare
from .paired_cost import pin
from .water_frames import group_mean
from .water_interface import archive_manifest, archived_point, expanded, from_archive, photo


def native(root, env, air):
    import numpy as np
    from netCDF4 import Dataset

    from .audit_v6 import digest, require

    path = (
        root
        / "outputs/reviews/main-physics-20261207/native-annual-wave/native/263/extracted-130391813/A/1990/sechiba_wave_half_hour.nc"
    )
    restart = path.with_name("sechiba_start.nc")
    trace = (
        root / "outputs/reviews/main-physics-20261210/root-supply-parity/native-control/readback/263-observations.json"
    )
    files = {str(p.relative_to(root)): digest(p.read_bytes()) for p in (path, restart, trace)}
    require(
        files[str(path.relative_to(root))] == "893f677f39711f956be8da480e8e7a9264391daccb60cd931f7a5e2f5dfa97a5",
        "annual wave provenance",
    )
    with Dataset(path) as f:
        require((float(f["lon"][0]), float(f["lat"][0]), int(f["veget"][13])) == (83.0, 17.0, 14), "263")
        require(
            f["time_counter"].calendar == "noleap" and f["time_counter"].units == "seconds since 1961-01-01 00:00:00",
            "clock",
        )
        steps = np.arange(508081, 525601)
        np.testing.assert_array_equal(f["time_counter_bounds"][:], np.column_stack((steps - 1, steps)) * 1800)

        def read(name):
            v = f[name]
            data = v[:, 13, 0, 0] if v.ndim == 4 else v[:, 0, 0]
            require(not np.ma.is_masked(data) and np.isfinite(data).all(), name)
            return np.array(data, float).reshape(365, 48)

        for field, values, atol in [
            ("swdown", env["swdown"], 6.2e-5),
            ("qair", air, 1e-9),
            ("tair", env["t2m"], 1.6e-5),
        ]:
            np.testing.assert_allclose(read(field), values, atol=atol, rtol=0)
        water, q, lai = map(read, ("humrel", "qsurf", "lai"))
        require(np.all(np.ptp(lai[:, :47], axis=1) == 0), "daily LAI")
        np.testing.assert_array_equal(lai[:-1, -1], lai[1:, 0])
    with Dataset(restart) as f:

        def lag(field, first):
            return np.r_[first, field.ravel()[:-1]].reshape(365, 48)

        w = lag(water, float(f["humrel"][0, 13, 0, 0]))
        q = lag(q, float(f["qsurf"][0, 0, 0]))
    observed = json.loads(trace.read_bytes())["records"]["DIFF_IN"]
    require(len(observed) == 59, "native checks")
    for field, values, atol in (("humrel", w, 6e-8), ("qsurf", q, 2e-9), ("lai", lai[:, :1].repeat(48, axis=1), 1e-7)):
        np.testing.assert_allclose(
            [r[field] for r in observed], values.ravel()[[r["k"] - 508081 for r in observed]], rtol=0, atol=atol
        )
    return w, q, lai[:, 0], files


def scenarios(w, q, lag_air):
    yield "reference", w, q
    yield "air", w, lag_air
    for width in (48, 12, 6, 4, 2):
        yield f"water{width}", group_mean(w, width), q
    # Only average the surface increment over air. Retain weather timing.
    for width in (12, 6, 2):
        humidity = lag_air + group_mean(q - lag_air, width)
        yield f"humidity{width}", w, humidity
        yield f"both{width}", group_mean(w, width), humidity
    yield "hour_air", group_mean(w, 2), lag_air
    yield "hour_six", group_mean(w, 2), lag_air + group_mean(q - lag_air, 12)


def response(pair, env, template):
    import jax

    def gpp(scale):
        return photo(pair.at[1].set(pair[1] * scale), env, template)

    y, d = jax.jvp(gpp, (1.0,), (1.0,))
    return y, d, gpp(1.1) - y


def recover(grid, curves):
    """Fit all twelve totals with equal squared-error weights, then return to the fine clock."""

    fine = curves["reference"]
    centre = list(grid).index(100)
    for target in (90, 100, 110):
        truth = fine[list(grid).index(target)]
        for name, monthly in curves.items():
            for criterion in ("monthly", "annual", "offset"):
                diff = monthly - truth
                if criterion == "offset":
                    # Oracle month-specific additive correction fitted at the centre only.
                    diff = diff + (fine[centre] - monthly[centre])
                loss = diff.sum(1) ** 2 if criterion == "annual" else (diff**2).sum(1)
                ix = int(loss.argmin())
                yield dict(
                    target=target,
                    case=name,
                    criterion=criterion,
                    recovered=grid[ix],
                    boundary=int(ix in (0, len(grid) - 1)),
                    loss=loss[ix],
                    fit_month_pct=100 * abs(diff[ix]).sum() / truth.sum(),
                    return_month_pct=100 * abs(fine[ix] - truth).sum() / truth.sum(),
                )


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import EDGES, digest, require, write_csv

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "cpu")
    start = perf_counter()
    m = archive_manifest(args.root, args.archive)
    (row,) = [r for r in m["shards"] if r["landpoint_id"] == "263.0-107.0" and r["year"] == 1990]
    loaded = archived_point(args.root, args.archive, m, row)
    frames, _, _, _, template_sha = capture(args.root)
    template = prepare(frames)
    env, air, _, pair, _, source = from_archive(args.root, loaded, frames, include_phase=False)
    w, q, lai, files = native(args.root, env, air)
    lag_air = env["qsurf"].copy()
    lag_air[0, 0] = q[0, 0]
    require((env["veget"] > 0).all(), "active vegetation")
    calc = jax.jit(jax.vmap(response, in_axes=(0, 0, None)))
    simple = jax.jit(jax.vmap(photo, in_axes=(0, 0, None)))
    records, scores, estimates = [], [], []
    grid = np.arange(75, 126)
    metrics = ("gpp", "slope", "plus10")
    for canopy, leaf in (("native_lai", lai), ("v6_lai", pair[:, 0])):
        fixed = np.column_stack((leaf, pair[:, 1]))
        curves = {}
        for name, water, humidity in scenarios(w, q, lag_air):
            inputs = expanded(env, water, qsurf=humidity)
            t = perf_counter()
            pieces = []
            for day in range(0, 365, 16):
                ix = np.minimum(day + np.arange(16), 364)
                batch = {k: v[ix] for k, v in inputs.items()}
                val = np.asarray(calc(fixed[ix], batch, template))
                if name == "reference":
                    np.testing.assert_allclose(
                        val[0], np.asarray(simple(fixed[ix], batch, template)), atol=1e-10, rtol=0
                    )
                pieces.append(val)
            y = np.concatenate(pieces, axis=1)[:, :365]
            seconds = perf_counter() - t
            require(np.isfinite(y).all(), name)
            monthly = np.add.reduceat(y, EDGES[:-1], axis=1)
            if name == "reference":
                base, ref = y, monthly
            for i in range(12):
                records.append(
                    dict(canopy=canopy, case=name, month=i + 1, **dict(zip(metrics, monthly[:, i], strict=True)))
                )
            score = dict(canopy=canopy, case=name, seconds=seconds)
            for j, key in enumerate(metrics):
                denom = np.abs(ref[j]).sum()
                require(denom > 0, key)
                score[key + "_sum"] = y[j].sum()
                score[key + "_daily_pct"] = 100 * abs(y[j] - base[j]).sum() / abs(base[j]).sum()
                score[key + "_monthly_pct"] = 100 * abs(monthly[j] - ref[j]).sum() / denom
                score[key + "_bias_pct"] = 100 * (monthly[j] - ref[j]).sum() / denom
            scores.append(score)
            if name in ("reference", "water48", "water12", "water6", "water2", "hour_six", "humidity12"):
                # Reuse the compiled single forward and fixed weather inputs.
                batches = []
                for day in range(0, 365, 16):
                    ix = np.minimum(day + np.arange(16), 364)
                    batches.append((fixed[ix], jax.device_put({k: v[ix] for k, v in inputs.items()})))
                totals = []
                for pct in grid:
                    days = np.concatenate([np.asarray(simple(x * [1.0, pct / 100], b, template)) for x, b in batches])[
                        :365
                    ]
                    totals.append(np.add.reduceat(days, EDGES[:-1]))
                curves[name] = np.array(totals)
                require(np.isfinite(curves[name]).all(), name)
                np.testing.assert_allclose(curves[name][25], monthly[0], rtol=0, atol=1e-9)
                np.testing.assert_allclose(curves[name][35], monthly[0] + monthly[2], rtol=0, atol=1e-9)
        estimates.extend(dict(canopy=canopy, **item) for item in recover(grid, curves))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "months.csv", records)
    write_csv(args.output / "recovery.csv", estimates)
    write_csv(args.output / "scores.csv", scores)
    info = dict(
        inputs=files,
        source=source,
        template_sha=template_sha,
        command=sys.argv,
        python=sys.executable,
        cpu=args.cpu,
        jax=jax.__version__,
        numpy=np.__version__,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        seconds=perf_counter() - start,
        summary_sha=digest((args.output / "scores.csv").read_bytes()),
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(info["seconds"], info["peak_mib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    run(parser.parse_args())
