"""Launch the unmodified standalone command under a file-access audit or verify its 50-year replay."""

import argparse
import json
import os
import re
import runpy
import sys
from pathlib import Path

from . import large_runtime_check as original
from .delivery_capture import sha, verify

BASE = original.OUT.parent.parent / "growth_a9103e80"
LABELS = ("m96-18", "lstm-18")


def paths(root, name, version, attempt):
    verify(name in LABELS and re.fullmatch("[0-9]{2}", version) and re.fullmatch("[0-9]{2}", attempt), "runtime name")
    directory = root / BASE / name
    return directory / ("runtime-" + version) / "model", root / original.OUT / original.EXAMPLE, directory / ("replay-" + attempt)


def invoke(root, name, version, attempt, cpu, pin):
    """No import or read of the fitting pipeline, fitted optimizer or simulation labels."""
    model, inputs, result = paths(root, name, version, attempt)
    verify(not result.exists() and re.fullmatch("[a-f0-9]{64}", pin), "existing result or unpinned model")
    seen = set()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(root) and not path.is_relative_to(result):
                seen.add(path)

    sys.addaudithook(audit)
    sys.argv = [
        "large_runtime", "--cpu", str(cpu), "--inputs", str(inputs), "--model", str(model),
        "--input-pin", original.INPUT_DIGEST, "--model-pin", pin, "--output", str(result),
        "--signed", "--gradient", "--reuse-weather",
    ]
    runpy.run_module(__package__ + ".large_runtime", run_name="__main__")
    original.check_opens(seen, model, inputs)
    record = dict(project_data=sorted(p.relative_to(root).as_posix() for p in seen), report=sha((result / "run.json").read_bytes()))
    with (result / "audit.json").open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2, allow_nan=False)


def compare(root, name, version, attempt, pins):
    import numpy as np

    from . import compact_package as pkg
    from . import growth_eval as ev
    from . import growth_runtime as runtime
    from . import large_cost_report as cost
    from . import large_runtime as live

    runtime.existing_runtime()
    model, inputs, result = paths(root, name, version, attempt)
    audit = json.loads((result / "audit.json").read_bytes())
    original.check_opens({root / f for f in audit["project_data"]}, model, inputs)
    r = json.loads(ev.store.origin.verified(result / "run.json", audit["report"]))
    a, mpin = live.read(model, "model", r["model"])
    live.read(inputs, "inputs", original.INPUT_DIGEST)
    speed_folder, b, spin = ev.run.sealed(root, name, "runtime", runtime.SOURCES)
    folder, train, epin = ev.run.sealed(root, name, "train-eval", ev.SOURCES, pins["train"][name])
    verify(
        speed_folder == model.parent and mpin == b["package"] and b["site"] == original.EXAMPLE
        and b["inputs"] == original.INPUT_DIGEST == r["inputs"] and r["signed"] and r["weather_reuse"]
        and a["fit"] == b["fit"] == train["fit"] and a["fit"]["report"] == pins["fit"][name]
        and a["fit"]["step"] == 1404 and a["network"] == a["fit"]["weights"] and a["cohort"] == "P3"
        and a["model"] == name.removesuffix("-18") and r["multipliers"] == [1.0] * 4
        and r["runtime_sha256"] == sha(Path(live.__file__).read_bytes()), "runtime endpoint",
    )
    live.weights(model, mpin)
    path = folder / original.EXAMPLE
    site, _ = ev.store.sealed(path, train["sites"][original.EXAMPLE])
    item = site["modes"]["signed"]
    speed = b["speed"]
    checked = cost._speed(b, dict(nominal_parameters=site["params"]), speed["status"] == "ok")
    verify(item["outcome"] is not None and speed["status"] == "ok", "no accepted signed reference")
    daily = pkg.read_npz(path / "signed.npz", item["checksum"])["obs"]
    trial = pkg.read_npz(result / "forecast.npz", r["archive"])
    np.testing.assert_array_equal(trial["annual"], ev.core.annual(trial["daily"]))
    np.testing.assert_array_equal(r["nominal"], site["params"])
    np.testing.assert_allclose(np.array(r["multiplier_gradient"]) / np.array(r["nominal"]), r["physical_gradient"], rtol=1e-12)
    d = speed["signed"]["duality"]
    check = original.compare_values(
        trial["daily"], daily, [r["value"], *r["multiplier_gradient"]], [d["reverse_value"], *d["multiplier_gradient"]],
    )
    verify(check["passed"] and d["passed"], "standalone replay or gradient direction")
    for mode in ev.ev.score.MODES:
        forecast = site["modes"][mode]["calls"]["full"]
        run = speed[mode]["forward"]
        verify(run["status"] == forecast["status"], "different acceptance on standalone kernel")
        if run["status"] == "ok":
            for pool in ("AGB", "BGB"):
                np.testing.assert_allclose(
                    run["warmup"]["diagnostics"]["terminal"][pool], forecast["terminal"][pool], atol=1e-8, rtol=1e-10,
                )
    return dict(
        model=name, package=mpin, bytes=b["bytes"], input=original.INPUT_DIGEST, fit=a["fit"]["report"],
        speed=spin, evaluation=epin, report=audit["report"], audit=sha((result / "audit.json").read_bytes()),
        metrics=checked, **check,
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--root", required=True, type=Path)
    arg.add_argument("--model", required=True, choices=LABELS)
    arg.add_argument("--version", default="01")
    arg.add_argument("--attempt", default="01")
    arg.add_argument("--cpu", type=int, required=True)
    arg.add_argument("--model-pin", required=True)
    args = arg.parse_args()
    invoke(args.root.resolve(), args.model, args.version, args.attempt, args.cpu, args.model_pin)
