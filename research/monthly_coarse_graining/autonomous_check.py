"""No state resets. Read archived outputs only after each independent rollout."""

import argparse
import json
import sys
import time
from pathlib import Path

from .autonomous import encode, load_case, model
from .delivery_capture import sha, verify
from .fast_assim import DAYS, FIELDS, PARAMS, check, kernels
from .paired_cost import pin


def reference(folder, info):
    import numpy as np

    for key, field in (("inputs", "pack"), ("checks", "checks")):
        verify(sha((folder / (key + ".npz")).read_bytes()) == info[field], "reference hash")
    with np.load(folder / "inputs.npz") as f:
        gpp = f["drivers"][:, 0]
    with np.load(folder / "checks.npz") as f:
        daily = f["reference"]
    x = np.column_stack((daily[:, :2], gpp, daily[:, 2:]))
    lengths = np.tile(DAYS, len(x) // 365)
    ends = np.cumsum(lengths)
    y = np.add.reduceat(x, ends - lengths, axis=0)
    y[:, :2] /= lengths[:, None]
    return np.column_stack((y, x[ends - 1, :2]))


def run(args):
    tic = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import write_csv

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "CPU x64")
    args.output.mkdir(exist_ok=False, parents=True)
    fwd, diff = kernels(model)
    cases = (args.root / "cases" / "run.json").read_bytes()
    weights = {}
    training = {}
    hashes = {}
    for label in ("reference", "weak", "adaptive"):
        path = args.root / label
        data = json.loads((path / "run.json").read_bytes())
        file = path / "weights.npz"
        verify(data["cases"] == sha(cases) and sha(file.read_bytes()) == data["weights"], "weights")
        if training:
            verify(training == data["training"], "training split")
        training = data["training"]
        hashes[label] = data["weights"]
        with np.load(file) as f:
            weights[label] = dict(f)
    scores = []
    fd = []
    timing = []
    series = []
    q = np.ones(4)
    for key, info in json.loads(cases)["cases"].items():
        path = args.root / "cases" / (key + ".npz")
        verify(sha(path.read_bytes()) == info["case"], "case")
        case = load_case(path)
        years = len(case["co2"])
        start = int(case["start"])
        n_fit = training[key]["years"] if key in training else 0
        split = "space" if key not in training else "future"
        results = {}
        for label, w in weights.items():
            drivers = encode(case, w)
            inputs = (case["initial"], case["params"], drivers)
            values = tuple(map(np.asarray, fwd(*inputs, q)))
            results[label] = (check(values), float(values[1].max()))
            if label != "reference" or key not in ("359b", "109"):
                continue
            jac, aux = diff(*inputs, q)
            np.testing.assert_allclose(check(aux), values[0], atol=1e-8, rtol=0)
            verify(np.isfinite(jac).all(), "jacobian")
            times = []
            for _ in range(5):
                t = time.perf_counter()
                x = encode(case, w)
                t1 = time.perf_counter()
                check(tuple(map(np.asarray, fwd(inputs[0], inputs[1], x, q))))
                t2 = time.perf_counter()
                diff(*inputs, q)
                times.append([t1 - t, t2 - t1, time.perf_counter() - t2])
            enc, f, g = np.median(times, axis=0)
            timing.append(dict(key=key, years=years, encoder=enc, carbon=f, ad=g))
            for i, d in enumerate(np.eye(4)):
                step = 1e-6
                plus = check(tuple(map(np.asarray, fwd(*inputs, q + step * d))))
                minus = check(tuple(map(np.asarray, fwd(*inputs, q - step * d))))
                central = (plus - minus) / (2 * step)
                for j in range(4):
                    delta = jac[:, j, i] - central[:, j]
                    fd.append(
                        dict(
                            key=key,
                            param=PARAMS[i],
                            variable=FIELDS[j],
                            step=step,
                            rel=np.linalg.norm(delta) / max(1e-10, np.linalg.norm(central[:, j])),
                            max_abs=np.max(abs(delta)),
                        )
                    )
        truth = reference(args.packs / key, info)
        for label, (y, balance) in results.items():
            for part, lo in [("all", 0), (split, n_fit * 12)]:
                if lo == len(y):
                    continue
                row = dict(
                    key=key,
                    site=info["site"],
                    model=label,
                    split=part,
                    start=start + lo // 12,
                    years=years - lo // 12,
                    balance=balance,
                )
                for j, k in enumerate(FIELDS[:8]):
                    yp, yt = y[lo:, j], truth[lo:, j]
                    row[k + "_rmse"] = np.mean((yp - yt) ** 2) ** 0.5
                    pred, ref = (yp[-1], yt[-1]) if k.endswith("_END") else (yp.mean(), yt.mean())
                    row[k + "_value"] = pred
                    row[k + "_truth"] = ref
                    row[k + "_bias"] = (pred - ref) / max(abs(ref), 1e-12)
                scores.append(row)
            for i in range(years):
                sl = slice(i * 12, (i + 1) * 12)
                row = dict(key=key, model=label, year=start + i, split="train" if i < n_fit else split)
                for j in (2, 3, 4, 5, 6, 7):
                    for suffix, seq in [("", y), ("_truth", truth)]:
                        row[FIELDS[j] + suffix] = seq[sl, j].sum() if j < 6 else seq[sl, j][-1]
                series.append(row)
        print(key, years, round(truth[-1, 6], 1), [round(v[0][-1, 6], 1) for v in results.values()], flush=True)
    for name, rows in [("scores", scores), ("years", series), ("timing", timing), ("fd", fd)]:
        write_csv(args.output / (name + ".csv"), rows)
    report = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        model=sha(Path(__file__).with_name("autonomous.py").read_bytes()),
        carbon=sha(Path(__file__).with_name("fast_assim.py").read_bytes()),
        cases=sha(cases),
        weights=hashes,
        python=sys.executable,
        jax=jax.__version__,
        cpu_s=time.process_time(),
        wall_s=time.perf_counter() - tic,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "packs", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=6)
    run(cli.parse_args())
