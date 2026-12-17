"""Log the prototype's daily response to the same day-one perturbations as causal_teacher."""

import argparse
import json
import sys
import time
from pathlib import Path

from .causal_teacher import STEPS
from .paired_cost import pin


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import write_csv
    from .canopy_cost import capture, prepare
    from .causal_audit import pack
    from .causal_data import from_v6, packet, surface
    from .causal_water import column, make_month
    from .delivery_capture import sha, verify
    from .delivery_feedback import load_pair
    from .memory_swap import weights

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "runtime")
    tic = time.perf_counter()
    cal_raw = (args.transfer / "run.json").read_bytes()
    cal = json.loads(cal_raw)
    coeff = tuple(map(np.array, cal["coefficients"]))
    x, dz, zz, _, p, gas, _, _, init = from_v6(args, 1, 1962)
    frames, _, _, _, source = capture(args.root)
    verify(init == cal["inputs"][0] and source == cal["template"], "same calibration and template")
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    step, w = column(dz, zz), weights(dz)
    month = jax.jit(make_month(step, template, w))
    f, _, meta = load_pair(args.delivery / "control", args.delivery / "recorded", "109", 100)
    verify(meta["recorded"]["frames_sha256"] == cal["control"], "same control")
    _, tr, net, diagnostic = surface(step, w, f, 90)
    teacher = np.stack([net, tr], axis=-1).reshape(89, 48, 2)
    initial = packet(args, 100, 1)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, costs = [], []

    def simulate(delta, window=None):
        start = time.process_time()
        current = initial
        label = "free" if window is None else f"{window[0] + 1}-{window[1]}"
        boundaries = sorted({1, 31, 59, 90, *(window or ())})
        for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
            active = window is not None and window[0] <= a and b <= window[1]
            flags = np.array([float(active), float(active), np.inf])
            data = pack(x[a:b], teacher[a - 1 : b - 1] if active else None)
            current, out = jax.device_get(month(current, p * [1, 1, 1, 1 + delta], gas, coeff, data, int(b - a), flags))
            verify(all(np.isfinite(v).all() for v in jax.tree.leaves(out)), "trajectory")
            verify(abs(out["residual"]).max() < 1e-8 and abs(out["frames"][:, :, 7]).max() < 1e-8, "balance")
            for k, day in enumerate(range(a + 1, b + 1)):
                frame = out["frames"][k]
                rows.append(
                    dict(
                        delta=delta,
                        window=label,
                        day=day,
                        GPP=frame[:, 0].sum(),
                        NPP=out["npp"][k],
                        AGB=out["mass"][k, 0],
                        BGB=out["mass"][k, 1],
                        water=out["mc"][k] @ w,
                        mask=int((out["roots"][k] > 0) @ (2 ** np.arange(11))),
                        tr=frame[:, 1].sum(),
                        net=frame[:, 2].sum(),
                        forcing_gap=abs(frame[:, 1] - teacher[day - 2, :, 1]).sum() if active else 0.0,
                    )
                )
        costs.append(dict(delta=delta, window=label, cpu_s=time.process_time() - start))

    for delta in [0.0] + [v for h in STEPS for v in (h, -h)]:
        simulate(delta)
    for window in [(1, 90), (1, 59), (59, 90), *((a, a + 5) for a in range(59, 89, 5))]:
        simulate(0.0, window)
    prior = np.genfromtxt(args.transfer / "days.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
    for label, window in (("free", "free"), ("both", "2-90")):
        ref = prior[(prior["label"] == label) & (prior["pct"] == 100) & (prior["day"] <= 90)]
        actual = [r for r in rows if r["window"] == window and not r["delta"]]
        for key in ("day", "mask", "GPP", "NPP", "AGB", "BGB", "water"):
            np.testing.assert_allclose([r[key] for r in actual], ref[key.lower()], rtol=0, atol=1e-10)
    write_csv(args.output / "days.csv", rows)
    info = dict(
        command=sys.argv,
        transfer=sha(cal_raw),
        source=sha(Path(__file__).read_bytes()),
        inputs=sha((args.inputs / "run.json").read_bytes()),
        days=sha((args.output / "days.csv").read_bytes()),
        timings=costs,
        surface=diagnostic,
        seconds=time.perf_counter() - tic,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        python=sys.executable,
        jax=jax.__version__,
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "delivery", "inputs", "transfer", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
