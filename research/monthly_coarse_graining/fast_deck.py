"""Write a separate PFT14 run definition and verify the actual CPU driver operands."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .fast_assim import PARAMS, load
from .paired_cost import pin


def patch_deck(original, fitted):
    text = original.decode("utf8")
    for name in PARAMS:
        key = name + "__00014"
        pattern = rf"(?mi)^([ \t]*{key}[ \t]*=[ \t]*)[^ \t\r\n#]+"
        text, count = re.subn(pattern, lambda m: m[1] + format(fitted[name], ".17g"), text)
        verify(count == 1, key)
    return text.encode("utf8")


def run(args):
    tic = time.perf_counter()
    pin(args.cpu)
    os.environ["ORCHIDEE_REPO_ROOT"] = str(args.root.resolve())
    import numpy as np

    from jax_orchidee.driver import orchestration as driver
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference
    from jax_orchidee.runners.run_identity import runtime_identity

    ident = runtime_identity()
    verify(ident["backend"] == "cpu" and ident["x64"], "CPU x64")
    meta, _, base, _ = load(args.baseline)
    info = (args.result / "run.json").read_bytes()
    fit = json.loads(info)
    verify(fit["success"] and fit["inputs"] == meta["inputs"] and fit["site"] == meta["site"], "fit and pack")
    ref = resolve_paper_landpoint_reference(args.root, meta["site"])
    config = args.root / "configs/orchidee_man_250919.yaml"
    original = ref.used_run_def.read_bytes()
    verify(all(row["deck"] == sha(original) for row in meta["sources"]), "baseline deck")
    fitted = np.array([fit["params"][name] for name in PARAMS])
    np.testing.assert_array_equal(base * fit["scale"], fitted)

    def read(path, target):
        ctx = driver.prepare_paper_1961_driver_context(
            config, year=meta["start"], used_run_def_path=path, reference_run_dir=ref.output_dir
        )
        p = driver._compiled_stomate_parameter_values(ctx)
        actual = [p.alloc_min[13], p.residence_time[13], p.maint_resp_slope[13, 0], p.vcmax25[13]]
        np.testing.assert_allclose(actual, target, atol=1e-14, rtol=0)
        return dict(zip(PARAMS, map(float, actual), strict=True))

    before = read(ref.used_run_def, base)
    args.output.mkdir(parents=True, exist_ok=False)
    dest = args.output / "used_run.def"
    dest.write_bytes(patch_deck(original, fit["params"]))
    after = read(dest, fitted)
    report = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        python=sys.executable,
        runtime=ident,
        site=meta["site"],
        year=meta["start"],
        fit=sha(info),
        inputs=meta["inputs"],
        config=sha(config.read_bytes()),
        original=sha(original),
        candidate=sha(dest.read_bytes()),
        baseline=before,
        fitted=after,
        integration_days=0,
        cpu_s=time.process_time(),
        seconds=time.perf_counter() - tic,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(meta["site"], after, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "result", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
