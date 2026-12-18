"""Conditional C3 tests of temporal information and CPU scheduling, without fitting.

All cases use observed delivery trajectory inputs. No generated states are fed
back. See ARCHITECTURE.md for the boundary and the distinction from a rollout.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .delivery_feedback import canopy, load_pair, periods
from .paired_cost import paired, pin

WIDTHS = (2, 6, 12, 48)
SHARED = "t2m pb ca temp_growth rain swdown arjv control_salinity control_inudate qair istp".split()


def alternatives(water, base, threshold, widths=WIDTHS):
    """Change only supply to the C3 call. 'delta' is an oracle diagnostic."""
    import numpy as np

    verify(water.shape == base.shape and water.ndim == 2 and water.shape[1] == 48, "day shape")
    verify(np.isfinite(water).all() and np.isfinite(base).all(), "nonfinite")
    verify(np.all((water >= 0) & (water <= 1 + 1e-12)), "supply")
    yield "exact", 1, water
    for n in widths:
        verify(n > 0 and 48 % n == 0, "width")
        w = water.reshape(-1, n)
        b = base.reshape(-1, n)
        active = w > threshold
        count = active.sum(axis=1, keepdims=True)
        avg = np.where(active, w, 0.0).sum(axis=1, keepdims=True) / np.maximum(count, 1)
        # Both means and the gate use future information, deliberately.
        yield "start", n, w[:, :1].repeat(n, axis=1).reshape(water.shape)
        yield "mean", n, w.mean(axis=1, keepdims=True).repeat(n, axis=1).reshape(water.shape)
        yield "gated", n, np.where(active, avg, w).reshape(water.shape)
        # Exact baseline timing plus the response known at block entry only.
        yield "delta", n, np.clip(b + (w[:, :1] - b[:, :1]), 0.0, 1.0).reshape(water.shape)


def full_year(folder):
    import numpy as np

    from .threshold_capture import CHECKPOINT, SITE

    manifests = {}
    for kind in ("control", "recorded"):
        path = folder / kind
        meta = json.loads((path / "run.json").read_bytes())
        log = (path / "days.jsonl").read_bytes()
        verify(sha(log) == meta["ledger"] and meta["checkpoint"] == CHECKPOINT, kind)
        verify(meta["site"] == SITE and meta["year"] == 2002, kind)
        manifests[kind] = meta
    for key in ("ledger", "forcing", "deck_sha256", "parameters", "arjv", "source"):
        verify(manifests["control"][key] == manifests["recorded"][key], key)
    rows = [json.loads(r) for r in log.splitlines()]
    verify(len(rows) == 365 and all(r["clock"] == 718320 + 48 * r["day"] for r in rows), "daily clock")
    np.testing.assert_array_equal([r["day"] for r in rows], np.arange(1, 366))
    path = folder / "recorded/frames_365.npz"
    verify(sha(path.read_bytes()) == meta["frames"]["365"], "annual frames")
    with np.load(path, allow_pickle=False) as archive:
        f = dict(archive)
    np.testing.assert_array_equal(f["istp"].ravel(), np.arange(718321, 718321 + 365 * 48))
    np.testing.assert_array_equal(f["veget_max"], 1.0)
    np.testing.assert_allclose(f["gpp"].sum(1), [r["GPP"] for r in rows], atol=2e-9, rtol=0)
    np.testing.assert_allclose(f["humrel"].ravel()[1:], f["end_humrel"].ravel()[:-1], atol=1e-12, rtol=0)
    return f, manifests


def cases(folder):
    import numpy as np

    prior = folder / "delivery_20261217"
    for site in ("109", "359"):
        for pct in (100, 90, 110):
            f, _, meta = load_pair(prior / "control", prior / "recorded", site, pct)
            current = meta["control"]
            if pct == 100:
                ref, base = current, f
            for k in SHARED:
                np.testing.assert_array_equal(f[k], base[k])
            for key in ("checkpoint_sha256", "arjv", "forcing_sha256"):
                verify(ref[key] == current[key], key)
            expected = np.asarray(ref["parameters"]) * [pct / 100.0, 1.0, 1.0, 1.0]
            np.testing.assert_allclose(current["parameters"], expected, atol=1e-12, rtol=0)
            yield site, current["year"], pct, f, base, periods(site), meta
    f, meta = full_year(folder / "threshold_20261218")
    yield "109", 2002, 100, f, f, [("year", 0, 365), ("Jan2-15", 1, 15)], meta


def environment(f):
    import numpy as np

    from jax_orchidee.sechiba.enerbil import qsat_moisture_qsatcalc

    values = {
        k: f[k]
        for k in "veget veget_max t2m pb swdown ca temp_growth arjv control_salinity control_inudate vcmax lai qsurf humrel".split()
    }
    values["qsatt"] = np.asarray(qsat_moisture_qsatcalc(f["t2m"].ravel(), f["pb"].ravel())).reshape(-1, 48)
    return values


def calculate(exe, env, template):
    import numpy as np

    size = len(env["lai"])
    batches = []
    for i in range(0, size, 16):
        index = np.minimum(i + np.arange(16), size - 1)
        batches.append(np.asarray(exe({k: v[index] for k, v in env.items()}, template)))
    y = np.concatenate(batches)[:size]
    verify(np.isfinite(y).all(), "C3 output")
    return y


def schedule(width, tangent):
    """Map across blocks of time and vectorize the same 16 independent days."""
    import jax
    import jax.numpy as jnp

    from .canopy_cost import at_frame

    def forward(values, template):
        def block(seq):
            data, light, area = jax.tree.map(lambda v: v[seq], template)

            def one_day(day):
                args = {**data, **{k: day[k][seq].reshape(data[k].shape) for k in day}}
                return jax.vmap(at_frame)(args, light, area, day["lai"][seq], day["vcmax"][seq])[0]

            return jax.vmap(one_day)(values)

        by_block = jax.lax.map(block, jnp.arange(48).reshape(-1, width))
        return by_block.transpose(1, 0, 2).reshape(-1, 48)

    if not tangent:
        return forward

    def jvp(values, template):
        def at_scale(scale):
            return forward(dict(values, vcmax=scale * values["vcmax"]), template)

        return jax.jvp(at_scale, (1.0,), (1.0,))

    return jvp


def benchmark(env, template, ref, repeats):
    import jax
    import numpy as np

    days = np.linspace(0, 364, 16, dtype=int)
    inputs = jax.device_put(({k: v[days] for k, v in env.items()}, template))
    jax.block_until_ready(inputs)
    result = dict(days=(days + 1).tolist())
    for tangent in (False, True):
        compiled, meta = {}, {}
        for width in (1, 2, 12, 48):
            t = time.perf_counter()
            fn = schedule(width, tangent)
            exe = jax.jit(fn).lower(*inputs).compile()
            meta[width] = dict(compile_s=time.perf_counter() - t, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
            compiled[width] = lambda exe=exe: exe(*inputs)
            first = jax.block_until_ready(compiled[width]())
            np.testing.assert_allclose(first[0] if tangent else first, ref[days], atol=1e-10, rtol=0)
            if tangent:
                if width == 1:
                    check = np.asarray(first[1])
                    verify(np.isfinite(check).all(), "nonfinite tangent")
                np.testing.assert_allclose(first[1], check, atol=1e-10, rtol=1e-10)
            jax.block_until_ready(compiled[width]())
        timing = paired(compiled, repeats, inner=6)
        for width in compiled:
            meta[width].update(timing[width])
        result["jvp" if tangent else "forward"] = meta
    return result


def score(pred, truth, base_pred, base_truth):
    err = pred - truth
    response = pred - base_pred
    actual = truth - base_truth
    return dict(
        true_total=truth.sum(),
        predicted_total=pred.sum(),
        daily_abs=abs(err).sum(),
        true_zero=int((truth == 0).sum()),
        lost_zero=int(((truth == 0) & (pred != 0)).sum()),
        added_zero=int(((truth != 0) & (pred == 0)).sum()),
        max_abs=abs(err).max(),
        true_response=actual.sum(),
        response=response.sum(),
        response_daily_abs=abs(response - actual).sum(),
        response_daily_scale=abs(actual).sum(),
        opposite=int(((response * actual < 0) & (abs(actual) > 1e-10) & (abs(response) > 1e-10)).sum()),
    )


def run(args):
    start = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from jax_orchidee.sechiba.diffuco import MIN_SECHIBA

    from .audit_v6 import write_csv
    from .canopy_cost import capture, prepare

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "CPU x64")
    verify(args.repeats >= 3, "repeats")
    folder = args.root / "outputs/research/monthly_coarse_graining"
    args.output.mkdir(parents=True, exist_ok=False)
    frames, _, _, _, template_sha = capture(args.root)
    template = prepare(frames)
    calc = jax.jit(jax.vmap(canopy, in_axes=(0, None)))
    checks, summary, daily = [], [], []
    limit = float(MIN_SECHIBA)
    for site, year, pct, f, base, windows, meta in cases(folder):
        print("case", site, year, pct, flush=True)
        env = environment(f)
        ref = f["gpp"].sum(1)
        ref_base = base["gpp"].sum(1)
        if pct == 100:
            reference = {}
        for method, width, supply in alternatives(f["humrel"], base["humrel"], limit):
            y = calculate(calc, dict(env, humrel=supply), template)
            if method == "exact" or (method == "delta" and pct == 100):
                np.testing.assert_allclose(y, f["gpp"], atol=1e-10, rtol=0)
            if method == "exact":
                checks.append(dict(case=[site, year, pct], inputs=meta, gap=float(abs(y - f["gpp"]).max())))
            estimate = y.sum(1)
            key = (method, width)
            if pct == 100:
                reference[key] = estimate
            row = dict(site=site, year=year, pct=pct, method=method, steps=width)
            for label, a, b in windows:
                stats = score(estimate[a:b], ref[a:b], reference[key][a:b], ref_base[a:b])
                summary.append(dict(**row, period=label, **stats))
            for i, value in enumerate(estimate):
                daily.append(
                    dict(
                        **row,
                        day=i + 1,
                        gpp=value,
                        truth=ref[i],
                        response=value - reference[key][i],
                        actual=ref[i] - ref_base[i],
                    )
                )
        if year == 2002:
            timings = benchmark(env, template, f["gpp"], args.repeats)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "daily.csv", daily)
    report = dict(
        command=sys.argv,
        python=sys.executable,
        platform=platform.platform(),
        cpu=args.cpu,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        physics=subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip(),
        script=sha(Path(__file__).read_bytes()),
        template=template_sha,
        min_sechiba=limit,
        jax=jax.__version__,
        numpy=np.__version__,
        cases=checks,
        timing=timings,
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print("CPU seconds", report["cpu_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpu", default=2, type=int)
    parser.add_argument("--repeats", default=9, type=int)
    run(parser.parse_args())
