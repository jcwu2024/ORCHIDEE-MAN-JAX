"""Synthetic residence time recovery given monthly GPP, with other parameters fixed."""

import argparse
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .paired_cost import pin
from .zero_days import alternatives


def annual(ratio, initial, params, forcing):
    import jax
    import jax.numpy as jnp

    from .carbon_pilot import biomass
    from .feedback import feedback_day

    p = params.at[1].multiply(ratio)

    def advance(s, row):
        state, b = feedback_day(s, row, p)
        return state, jnp.append(biomass(state), b.npp)

    daily = jax.lax.scan(advance, initial, forcing)[1]
    years = daily.reshape(-1, 365, 3)
    return jnp.column_stack((years[:, :, :2].mean(1), years[:, :, 2].sum(1)))


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import SITES, write_csv
    from .feedback import load_pair

    start = time.perf_counter()
    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "runtime")
    args.output.mkdir(parents=True, exist_ok=False)
    direct = jax.jit(annual)
    tangent = jax.jit(lambda r, s, p, x: jax.jvp(lambda a: annual(a, s, p, x), (r,), (1.0,)))
    records, log, sources = [], [], []
    for site in (SITES[1], SITES[2]):
        _, w, _ = load_pair(args.root, args.archive, site, window=(site, 1962, 1991, 1))
        sources.extend(w.sources)
        s, p, f = w.states[0], w.params, w.forcing
        y = np.column_stack([w.reference[k].reshape(-1, 365).mean(1) for k in ("agb", "bgb", "npp")])
        y[:, 2] *= 365
        np.testing.assert_allclose(direct(1.0, s, p, f), y, atol=1e-8, rtol=0)

        def rms(pred, ix=slice(0, 20), j=0):
            return float(np.mean((pred[ix, j] - y[ix, j]) ** 2) ** 0.5)

        for mode, g in alternatives(f[:, 0], w.lengths):
            if mode.startswith("leak"):
                continue
            x = f.copy()
            x[:, 0] = g
            r = 0.9
            h = 1e-5
            before = np.asarray(direct(1.0, s, p, x))
            for step in range(12):
                pred, deriv = jax.device_get(tangent(r, s, p, x))
                d = deriv[:20, 0]
                correction = d @ (pred[:20, 0] - y[:20, 0]) / (d @ d)
                log.append(dict(site=site, mode=mode, step=step, ratio=r, rmse=rms(pred), correction=correction))
                verify(np.isfinite(correction) and 0.5 < r < 1.5, "unresolved step")
                if abs(correction) < 1e-8:
                    break
                r -= correction
            else:
                raise ValueError(("no convergence", site, mode))
            if mode in ("base", "move_positive"):
                verify(abs(r - 1) < 1e-6, "control recovery")
            central = (np.asarray(direct(r + h, s, p, x)) - np.asarray(direct(r - h, s, p, x))) / (2 * h)
            err = np.linalg.norm(central[:20, 0] - d) / np.linalg.norm(d)
            replay = np.asarray(direct(r, s, p, f))
            hold = slice(20, 30)
            records.append(
                dict(
                    site=site,
                    mode=mode,
                    true=p[1],
                    fit=p[1] * r,
                    bias_pct=100 * (r - 1),
                    steps=step + 1,
                    grad_relative=err,
                    train_before=rms(before),
                    train_fit=rms(pred),
                    test_before=rms(before, hold),
                    test_fit=rms(pred, hold),
                    test_restore=rms(replay, hold),
                    bgb_restore=rms(replay, hold, 1),
                    npp_restore=rms(replay, hold, 2),
                )
            )
            print(site, mode, round((r - 1) * 100, 5), round(err, 8), round(time.process_time(), 2), flush=True)
    write_csv(args.output / "recovery.csv", records)
    write_csv(args.output / "steps.csv", log)
    meta = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        inputs=sources,
        executable=sys.executable,
        jax=jax.__version__,
        x64=True,
        seconds=time.perf_counter() - start,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
