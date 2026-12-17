"""Perturb only GPP timing in long, conditional PFT14 carbon replays."""

import argparse
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .paired_cost import pin


def alternatives(gpp, lengths):
    """Redistribute within a month without inventing carbon in a zero month."""
    import numpy as np

    verify(len(gpp) == sum(lengths) and (gpp >= 0).all(), "nonnegative daily GPP")
    yield "base", gpp
    for eps in (1e-8, 1e-5):
        yield f"leak_{eps:g}", np.where(gpp == 0, eps, gpp)
    cuts = np.r_[0, np.cumsum(lengths)]
    for mode in ("move_to_zero", "move_positive", "mean_positive", "mean_all"):
        x = gpp.copy()
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            y = x[lo:hi]
            active = y > 0
            if not active.any():
                continue
            k = y.argmax()
            if mode.startswith("move"):
                eps = min(1e-8, y[k] / (2 * len(y)))
                delta = eps * (~active).sum()
                if mode == "move_to_zero":
                    y[~active] = eps
                elif active.sum() > 1:
                    y[y.argsort()[-2]] += delta
                else:
                    continue
                y[k] -= delta
            elif mode == "mean_positive":
                y[active] = y[active].mean()
            else:
                y[:] = y.mean()
        np.testing.assert_allclose(np.add.reduceat(x - gpp, cuts[:-1]), 0, atol=1e-10, rtol=0)
        yield mode, x


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import SITES, write_csv
    from .carbon_pilot import biomass
    from .feedback import feedback_day, load_pair, maintenance
    from .feedback_audit import trajectory

    start = time.perf_counter()
    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "runtime")
    args.output.mkdir(parents=True, exist_ok=False)
    compiled = jax.jit(trajectory, static_argnums=3)
    records, annual, sources = [], [], []
    estimate = jax.jit(jax.vmap(maintenance, (0, 0, 0, None)))
    for site in (SITES[1], SITES[2]):
        fixed, w, _ = load_pair(args.root, args.archive, site, window=(site, 1962, 1991, 1))
        sources.extend(w.sources)
        s, p, f = w.states[0], w.params, w.forcing
        raw = np.asarray(estimate(w.states[:-1, :12], f[:, 1], f[:, 2], p[2]))
        np.testing.assert_allclose(raw, fixed.forcing[:, 1:13], atol=1e-11, rtol=0)
        g = f[:, 0]
        cuts = np.r_[0, np.cumsum(w.lengths)[:-1]]
        for mode, x in alternatives(g, w.lengths):
            forcing = f.copy()
            forcing[:, 0] = x
            tic = time.perf_counter()
            states, b = jax.device_get(compiled(s, p, forcing, feedback_day))
            seconds = time.perf_counter() - tic
            verify(np.isfinite(states).all() and (states[:, :12] >= 0).all(), "stocks")
            if mode == "base":
                np.testing.assert_allclose(states, w.states[1:], atol=1e-8, rtol=0)
                np.testing.assert_allclose(b.npp, w.reference["npp"], atol=1e-9, rtol=0)
            carbon = np.diff(np.r_[s[:12].sum(), states[:, :12].sum(1)]) - b.npp + b.dead.sum(1) + b.turnover.sum(1)
            np.testing.assert_allclose(carbon, 0, atol=1e-9, rtol=0)
            np.testing.assert_allclose(x - b.maintenance - b.growth, b.npp, atol=1e-10, rtol=0)
            agb, bgb = np.asarray(jax.vmap(biomass)(states)).T
            records.append(
                dict(
                    site=site,
                    mode=mode,
                    zeros=int((x == 0).sum()),
                    changed=int((x != g).sum()),
                    gpp=x.sum(),
                    daily_l1=abs(x - g).sum(),
                    max_month_error=abs(np.add.reduceat(x - g, cuts)).max(),
                    npp=b.npp.sum(),
                    maintenance=b.maintenance.sum(),
                    growth=b.growth.sum(),
                    credit=b.credit.sum(),
                    agb=agb[-1],
                    bgb=bgb[-1],
                    max_residual=abs(carbon).max(),
                    seconds=seconds,
                )
            )
            for i in range(30):
                sl = slice(i * 365, (i + 1) * 365)
                annual.append(
                    dict(
                        site=site,
                        mode=mode,
                        year=1962 + i,
                        zero_days=int((x[sl] == 0).sum()),
                        gpp=x[sl].sum(),
                        npp=b.npp[sl].sum(),
                        agb=agb[sl][-1],
                        bgb=bgb[sl][-1],
                        mean_agb=agb[sl].mean(),
                        mean_bgb=bgb[sl].mean(),
                    )
                )
        print(site, len(states), round(time.process_time(), 2), flush=True)
    write_csv(args.output / "runs.csv", records)
    write_csv(args.output / "annual.csv", annual)
    data = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        inputs=sources,
        jax=jax.__version__,
        x64=True,
        executable=sys.executable,
        seconds=time.perf_counter() - start,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(data, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
