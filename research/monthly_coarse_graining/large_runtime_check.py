"""Run the standalone CLI under an input audit, or compare its outputs to the separately measured fit."""

import argparse
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

EXAMPLE = "021.0-111.0"
INPUT_DIGEST = "ffcaf3e4c3302830793954b04a8dceb62443ef08f94758d43349f0261d7f65ca"
TOL = 1.0e-8
OPTIONS = ("P1-m48", "P3-m48", "P3-m96", "P3-wide", "P3-lstm")
OUT = Path("outputs/research/monthly_coarse_graining/large_f660541f/standalone")


def layout(root, model, reuse=True):
    if model not in OPTIONS:
        raise ValueError("unexpected model")
    parent = root / OUT
    return parent / model, parent / EXAMPLE, parent / (model + ("-reuse" if reuse else "-raw"))


def check_opens(paths, model, inputs):
    expected = {model / f for f in ("manifest.json", "sha256.txt", "network.npz")}
    expected.update(inputs / f for f in ("manifest.json", "sha256.txt", "initial.npz", "forcing.npz"))
    if paths != expected:
        raise ValueError("standalone data mismatch " + str(paths ^ expected))


def invoke(root, key, cpu, reuse=True):
    """Do not import training code here. Log Python file opens under the physical project root."""
    model, inputs, result = layout(root, key, reuse)
    pin = (model / "sha256.txt").read_text(encoding="ascii").strip()
    if result.exists():
        raise FileExistsError(str(result))
    seen = set()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(root) and not path.is_relative_to(result):
                seen.add(path)

    sys.addaudithook(audit)
    sys.argv = [
        "large_runtime",
        "--cpu",
        str(cpu),
        "--inputs",
        str(inputs),
        "--model",
        str(model),
        "--input-pin",
        INPUT_DIGEST,
        "--model-pin",
        pin,
        "--output",
        str(result),
        "--signed",
        "--gradient",
    ]
    if reuse:
        sys.argv.append("--reuse-weather")
    runpy.run_module(__package__ + ".large_runtime", run_name="__main__")
    check_opens(seen, model, inputs)
    audit = dict(
        project_data=sorted(x.relative_to(root / OUT).as_posix() for x in seen),
        report=hashlib.sha256((result / "run.json").read_bytes()).hexdigest(),
    )
    with (result / "audit.json").open("x", encoding="utf8") as f:
        json.dump(audit, f, indent=2)


def compare_values(obs, target, projected, original):
    import numpy as np

    x, y = np.asarray(projected), np.asarray(original)
    if obs.shape != target.shape or obs.shape != (18250, 6) or x.shape != y.shape or x.shape != (5,):
        raise ValueError("expected a full daily record and four parameters")
    if not all(np.isfinite(t).all() for t in (obs, target, x, y)):
        raise ValueError("nonfinite values")
    zero = int(np.count_nonzero((obs[:, 0] == 0) != (target[:, 0] == 0)))
    delta = float(np.max(abs(obs - target)))
    return dict(
        zero_gpp_mismatches=zero,
        daily_max_abs=delta,
        projection_and_grad_abs=abs(x - y).tolist(),
        passed=bool(not zero and delta <= TOL and np.allclose(x, y, rtol=TOL, atol=TOL)),
    )


def compare(root, key, reuse=True):
    import numpy as np

    from . import compact_package as pkg
    from . import large_eval, large_eval_core, large_eval_speed
    from . import large_run as run
    from . import large_runtime as live
    from .delivery_capture import sha, verify

    model, inputs, result = layout(root, key, reuse)
    audit = json.loads((result / "audit.json").read_bytes())
    check_opens({root / OUT / p for p in audit["project_data"]}, model, inputs)
    raw = (result / "run.json").read_bytes()
    verify(sha(raw) == audit["report"], "standalone receipt")
    r = json.loads(raw)
    stage, arch = key.split("-")
    a, pin = live.read(model, "model", r["model"])
    live.read(inputs, "inputs", INPUT_DIGEST)
    verify(
        r["runtime_sha256"] == sha(Path(live.__file__).read_bytes())
        and r["inputs"] == INPUT_DIGEST
        and r["signed"]
        and r["weather_reuse"] is reuse
        and r["multipliers"] == [1.0] * 4
        and a["cohort"] == stage
        and a["model"] == arch
        and a["network"] == a["fit"]["weights"],
        "standalone setup",
    )
    folder, ev, eval_pin = run.read(root, stage, arch, "eval", large_eval.SOURCES)
    _, speed, speed_pin = run.read(root, stage, arch, "speed", large_eval_speed.SOURCES)
    verify(ev["fit"] == speed["fit"] == a["fit"], "unmatched fit")
    site, _ = run.store.sealed(folder / EXAMPLE, ev["sites"][EXAMPLE])
    item = site["modes"]["signed"]
    measured = speed["speed"]["signed"]
    verify(item["outcome"] is not None and measured["status"] == "ok", "no complete signed comparison")
    daily = pkg.read_npz(folder / EXAMPLE / "signed.npz", item["checksum"])["obs"]
    trial = pkg.read_npz(result / "forecast.npz", r["archive"])
    np.testing.assert_array_equal(trial["annual"], large_eval_core.annual(trial["daily"]))
    np.testing.assert_array_equal(r["nominal"], site["params"])
    np.testing.assert_allclose(
        np.asarray(r["multiplier_gradient"]) / np.array(r["nominal"]), r["physical_gradient"], rtol=1.0e-12
    )
    d = measured["duality"]
    checks = compare_values(
        trial["daily"], daily, [r["value"], *r["multiplier_gradient"]], [d["reverse_value"], *d["multiplier_gradient"]]
    )
    return dict(
        model=key,
        manifest=pin,
        inputs=INPUT_DIGEST,
        fit=a["fit"]["report"],
        network=a["network"],
        audit=sha((result / "audit.json").read_bytes()),
        report=audit["report"],
        eval=eval_pin,
        speed=speed_pin,
        reused=reuse,
        cpu_s=r["cpu_s"],
        wall_s=r["wall_s"],
        **checks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--model", choices=OPTIONS, required=True)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    if args.compare:
        print(json.dumps(compare(args.root.resolve(), args.model, not args.raw), allow_nan=False))
    else:
        invoke(args.root.resolve(), args.model, args.cpu, not args.raw)
