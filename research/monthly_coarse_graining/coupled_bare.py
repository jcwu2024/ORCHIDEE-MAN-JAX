"""Feed a trained virtual evaporation budget through the real paper driver.

One fresh CPU process per run. All initial conditions and meteorology come
from the ordinary restart and forcing files. Observations are checks only.
"""

import argparse
import json
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from .bare_trial import initial, readout
from .bare_trial import inputs as features
from .delivery_capture import prepare, row_for, sha, transition, verify
from .fit_water import scripts
from .memory_inputs import runtime
from .stage_capture import Stages, inputs
from .stage_replay import validate


class EquivalentBudget(NamedTuple):
    """Only tmcint - tmc - flux_bottom is meaningful for this adapter."""

    tmc: object
    flux_bottom: object


def trained(folder, key, digest):
    import jax
    import numpy as np

    from .water_decoder import Scale

    path = folder / (key + ".npz")
    verify(sha(path.read_bytes()) == digest, "bare checkpoint")
    tree = jax.tree.structure((initial(17), Scale(0, 1)))
    with np.load(path, allow_pickle=False) as z:
        verify(len(z.files) == tree.num_leaves, "checkpoint leaves")
        arrays = [z[f"arr_{i}"] for i in range(tree.num_leaves)]
    expected = jax.tree.leaves((initial(17), Scale(np.empty(14), np.empty(14))))
    for x, y in zip(arrays, expected, strict=True):
        verify(x.shape == y.shape and np.isfinite(x).all(), "weight shape or value")
    p, norm = jax.tree.unflatten(tree, arrays)
    verify((norm.divisor > 0).all(), "trained scaling")
    return p, norm


def estimate(weights, mc, potential, penman, bare):
    """Same instant, predictor, units and mask as bare_trial, after the real solve."""
    import jax.numpy as jnp

    ratio = readout(*weights, features(mc, potential, penman, bare, True))
    return jnp.where(potential > 1e-8, ratio * potential, 0.0)


def substitute(weights, tiles, kw):
    """Single PFT14 mineral column. Only the diagnostic solve is replaced."""
    import jax.numpy as jnp

    from jax_orchidee.sechiba import hydrol as hy

    i = 3
    mc = tiles[i].solve.mc_final
    mask = kw["mask_soiltile"]
    verify(mc.shape == (1, 11) and mask.shape == (1, len(tiles)) and not kw["peat_hydro"], "PFT14 column")
    pot = jnp.asarray(kw["evapot"]).reshape(1)
    corr = jnp.asarray(kw["evapot_penm"])
    penman = corr.reshape(1) if corr.size == 1 else corr[:, i]
    budget = estimate(weights, mc, pot, penman, kw["frac_bare_ns"][:, i])
    # hydrol_soil 7110-7174 only uses the net virtual budget. This is not
    # prognostic storage or drainage. Inactive tiles are masked by HYDROL.
    total = hy.hydrol_total_moisture_content(mc, kw["dz_mm"])
    zero = jnp.zeros(mask.shape, dtype=mc.dtype)
    return EquivalentBudget(zero.at[:, i].set(total - budget), zero)


@contextmanager
def installed(weights):
    from jax_orchidee.driver import orchestration as driver
    from jax_orchidee.sechiba import hydrol as hy

    original = hy.hydrol_alt_residual_all_tiles_from_results
    driver._COMPILED_SECHIBA_SCAN_CACHE.clear()
    hy.hydrol_alt_residual_all_tiles_from_results = lambda tiles, **kw: substitute(weights, tiles, kw)
    try:
        yield
    finally:
        hy.hydrol_alt_residual_all_tiles_from_results = original
        driver._COMPILED_SECHIBA_SCAN_CACHE.clear()


def check_budget(weights, f, *, diagnose=False):
    """Check every call against the actual free-running states, not recorded inputs."""
    import numpy as np

    budget = estimate(weights, f["final_mc"], f["potential"], f["evapot_penm"], f["frac_bare"])
    np.testing.assert_array_equal(f["flux_bottom"], 0)
    gap = float(abs(f["tmcint"] - f["tmc_dummy"] - np.asarray(budget)).max())
    verify(gap < 1e-9, ("virtual budget", gap))
    under = np.asarray(f["under"], dtype=bool)
    if under.any():
        verify(diagnose, "outside training domain, repeat with --diagnose-low-water to inspect")
        # HYDROL hydrol_soil 6699-6727, 7159-7163. The original gates must
        # suppress uptake and the next bare limit irrespective of learned b.
        for name in ("end_humrel", "uptake", "limit_out"):
            verify(np.all(f[name][under] == 0), ("low-water suppression", name))
    return gap


def run(args):
    start = time.perf_counter()
    proc, identity = runtime(args)
    import numpy as np

    import jax_orchidee

    d = args.output
    manifest = json.loads(Path(__file__).with_name("DECODER_EVIDENCE.json").read_bytes())
    folder = args.root / manifest["root"] / "bare"
    meta = (folder / "run.json").read_bytes()
    verify(sha(meta) == next(r[3] for r in manifest["records"] if r[0] == "bare"), "training manifest")
    fit = json.loads(meta)
    key = args.variant
    digest = fit["records"][key]["checkpoint"]
    weights = trained(folder, key, digest)
    state, receipt, deck, _, _, provenance = inputs(args.root, args.site, identity)
    d.mkdir(parents=True, exist_ok=False)
    cfg, ctx, checks = prepare(args.root, d, receipt, deck, 1.0)
    expected = fit["inputs"][args.site]
    verify(checks["deck_sha256"] == expected["deck"], "parameter deck")
    for k, name in (("clock", "initial_clock"), ("forcing", "forcing_sha256"), ("restart", "checkpoint_sha256")):
        verify(expected[k] == receipt[name], k)
    report = dict(
        command=sys.argv,
        runtime=identity,
        python=sys.executable,
        module=jax_orchidee.__file__,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        physics=subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip(),
        scripts=scripts(
            [
                "coupled_bare",
                "bare_trial",
                "stage_capture",
                "stage_replay",
                "delivery_capture",
                "delivery_observer",
                "network_cost",
                "water_decoder",
            ]
        ),
        cpu=args.cpu,
        variant=key,
        fit=sha(meta),
        weights=digest,
        **provenance,
        **checks,
        **{k: receipt[k] for k in ("year", "site", "checkpoint_sha256", "forcing_sha256", "initial_clock")},
    )
    verify(
        report["physics"] == manifest["physics"] and report["scripts"]["bare_trial"] == fit["scripts"]["bare_trial"],
        "source",
    )
    obs = Stages(thermal=True)
    days = expected["days"]
    frames = []
    print("start", args.site, key, flush=True)
    with installed(weights), obs.installed(), (d / "days.jsonl").open("x", encoding="utf8") as log:
        for day in range(1, days + 1):
            result = transition(cfg, ctx, state, receipt["year"], day)
            verify(result.ready_for_day_end_state, day)
            if day == 1:
                ctx = result.prepared_context
            row = row_for(day, result, state)
            verify(row["clock"] == receipt["initial_clock"] + 48 * day, "clock")
            frames.append(obs.finish(day, row["clock"], row))
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            state = result.day_end_state
            if day == 1 or day % 20 == 0 or day == days:
                print(key, day, row["GPP"], time.process_time(), flush=True)
    f = {k: np.stack([day[k] for day in frames]) for k in frames[0]}
    _, gaps = validate(f)
    report.update(
        water_checks=gaps,
        budget_check=check_budget(weights, f, diagnose=args.diagnose_low_water),
        under_steps=int(f["under"].sum()),
        in_training_water_regime=not bool(f["under"].any()),
    )
    f["virtual_budget"] = f["tmcint"] - f.pop("tmc_dummy") - f.pop("flux_bottom")
    target = d / "coupled.npz"
    np.savez_compressed(target, **f)
    report.update(
        days=days,
        frames=sha(target.read_bytes()),
        daily=sha((d / "days.jsonl").read_bytes()),
        cpu_s=time.process_time(),
        wall_s=time.perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (d / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--site", choices=("109", "359"), required=True)
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument(
        "--diagnose-low-water",
        action="store_true",
        help="Keep out-of-regime failures for attribution after checking all native low-water gates.",
    )
    parser.add_argument(
        "--variant",
        required=True,
        choices=[f"{scope}_post_pen_{seed}" for scope in ("paired", "transfer") for seed in (17, 41, 83)],
    )
    run(parser.parse_args())
