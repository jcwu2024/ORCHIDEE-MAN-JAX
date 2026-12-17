"""Hold the flux estimator fixed and change its training histories and calibration length."""

import argparse
import json
import sys
import time
from pathlib import Path

from .paired_cost import pin


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import EDGES, write_csv
    from .canopy_cost import capture, prepare
    from .causal_audit import pack
    from .causal_compare import GRID, read, recover, vector
    from .causal_data import calibration_data, from_v6, packet
    from .causal_water import column, fit, make_month
    from .delivery_capture import sha, verify
    from .delivery_feedback import load_pair
    from .memory_swap import weights

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "runtime")
    tic = time.perf_counter()
    folder = args.transfer.parent
    original = (args.transfer / "run.json").read_bytes()
    ref = json.loads(original)
    x, dz, zz, _, p, gas, _, _, init = from_v6(args, 1, 1962)
    frames, _, _, _, source = capture(args.root)
    verify(source == ref["template"] and init == ref["inputs"][0], "same site and template")
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    w, step = weights(dz), column(dz, zz)
    month = jax.jit(make_month(step, template, w))
    blocks, diagnostics = {}, {}
    for pct in (100, 90, 110):
        f, _, info = load_pair(args.delivery / "control", args.delivery / "recorded", "109", pct)
        digest = info["recorded"]["frames_sha256"]
        verify(dict(pct=pct, digest=digest) in ref["inputs"], "training frames")
        features, tr, net, check = calibration_data(step, template, x, w, f, gas, 95)
        blocks[pct] = (features, tr, net)
        diagnostics[pct] = dict(**check, digest=digest)
    coeffs = {}
    for end in (59, 95):
        for arms in ((100,), (100, 90, 110)):
            subset = [jax.tree.map(lambda a: a[: 48 * (end - 1)], blocks[i]) for i in arms]
            joined = jax.tree.map(lambda *xs: np.concatenate(xs), *subset)
            coeffs[f"d{end}_{len(arms)}"] = fit(*joined)
    for a, b in zip(coeffs["d59_1"], ref["coefficients"], strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)
    # Preserve the exact baseline coefficients at sensitive thresholds.
    coeffs["d59_1"] = tuple(map(np.array, ref["coefficients"]))

    def trajectory(name, state, par, climate, weather, end):
        sequence = []
        for a, b in zip(EDGES[:-1], EDGES[1:], strict=True):
            a = max(a, 1)
            if a >= end:
                break
            state, o = jax.device_get(
                month(state, par, climate, coeffs[name], pack(weather[a:b]), int(b - a), np.array([0.0, 0.0, np.inf]))
            )
            verify(all(np.isfinite(v).all() for v in jax.tree.leaves(o)), "finite")
            verify(abs(o["residual"]).max() < 1e-8 and abs(o["frames"][:, :, 7]).max() < 1e-8, "balance")
            mask = (o["roots"] > 0) @ (2 ** np.arange(11))
            sequence.append(
                np.column_stack((o["frames"][:, :, 0].sum(1), o["npp"], mask, o["mc"] @ w, o["mass"]))[: b - a]
            )
        return np.concatenate(sequence)

    start = packet(args, 100, 1)
    meta = (folder / "teacher/run.json").read_bytes()
    teacher = json.loads(meta)
    verify(teacher["inputs"] == sha((args.inputs / "run.json").read_bytes()), "initial state")
    truth = {}
    for delta in GRID:
        path = folder / "teacher" / f"arm_{delta}.csv"
        verify(sha(path.read_bytes()) == teacher["arms"][path.name], "teacher")
        truth[delta] = vector(read(path))
    rows, fits = [], []
    for name in coeffs:
        pred = {}
        for delta in GRID:
            y = trajectory(name, start, p * [1, 1, 1, 1 + delta], gas, x, 90)
            pred[delta] = np.add.reduceat(y[:, :2], (0, 30, 58), axis=0)
            rows.append(
                dict(
                    fit=name,
                    delta=delta,
                    gpp=pred[delta][2, 0],
                    npp=pred[delta][2, 1],
                    mask=int(y[-1, 2]),
                    zero=int((y[-31:, 0] == 0).sum()),
                    water=y[-1, 3],
                )
            )
        fits.extend(dict(fit=name, **v) for v in recover(truth, pred))
        print(name, pred[0][2], pred[0.01][2] - pred[0][2], round(time.process_time(), 2), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "march.csv", rows)
    write_csv(args.output / "recovery.csv", fits)
    panel, inputs = [], []
    for i in (1, 2):
        for year in range(1967, 2003, 5):
            met, dy, zy, state, par, climate, d, mc, entry = from_v6(args, i, year)
            np.testing.assert_array_equal(dy, dz)
            np.testing.assert_array_equal(zy, zz)
            inputs.append(entry)
            for name in coeffs:
                y = trajectory(name, state, par, climate, met, 365)
                diff = y[:, :2] - np.column_stack((d["GPP"][1:], d["NPP"][1:]))
                err = abs(np.add.reduceat(diff, np.maximum(EDGES[:-1] - 1, 0), axis=0)).sum(0)
                mask = (d["nroot"][2:] > 0) @ (2 ** np.arange(11))
                panel.append(
                    dict(
                        fit=name,
                        site=entry["site"],
                        year=year,
                        monthly_pct=100 * err[0] / d["GPP"][1:].sum(),
                        npp_abs=err[1],
                        mask_days=int((y[:, 2] != mask).sum()),
                        zero_days=int(((y[:, 0] == 0) != (d["GPP"][1:] == 0)).sum()),
                        water_mae=abs((y[:, 3] - mc[2:] @ w)[EDGES[1:] - 2]).mean(),
                        agb_error=y[-1, 4] - d["AGB"][-1],
                        bgb_error=y[-1, 5] - d["BGB"][-1],
                    )
                )
            print(i, year, round(time.process_time(), 2), flush=True)
    write_csv(args.output / "cases.csv", panel)
    result = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        transfer=sha(original),
        teacher=sha(meta),
        diagnostics=diagnostics,
        coefficients=jax.tree.map(lambda a: a.tolist(), coeffs),
        inputs=inputs,
        cpu_s=time.process_time(),
        seconds=time.perf_counter() - tic,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        jax=jax.__version__,
        python=sys.executable,
    )
    (args.output / "run.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "delivery", "archive", "inputs", "transfer", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
