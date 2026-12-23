"""Export D3 final weight trees or one authenticated weather example for the independent runner."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import compact_package as pkg
from . import large_fit as fit
from . import large_run as run
from . import large_runtime as live
from . import teacher50_source as original
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_inputs as inputs
from .delivery_capture import sha, verify

SITE = fit.cost.SITE


def publish(folder, kind, record):
    item = dict(format=live.FORMAT, kind=kind, axes=live.AXES, outputs=live.OUTPUT, **record)
    data = (json.dumps(item, indent=2, allow_nan=False) + "\n").encode("ascii")
    with (folder / "manifest.json").open("xb") as f:
        f.write(data)
    pin = sha(data)
    with (folder / "sha256.txt").open("xb") as f:
        f.write((pin + "\n").encode("ascii"))
    return pin


def copy(source, target, pin):
    raw = store.origin.verified(source, pin)
    with target.open("xb") as f:
        f.write(raw)


def example(root, folder):
    # Only the D2 training pilot. No observations, archive labels, diagnostics or previous trajectories.
    site = SITE
    src = inputs.inputs(root, site)
    pin = bulk.pilot()["sites"][site]["inputs"]
    info, _ = store.sealed(src, pin)
    start, days, _, _ = inputs.load(src, site, digest=pin)
    weather = original.join(
        [pkg.read_npz(src / f"half-{year}.npz", info["blocks"][str(year)]["half"]) for year in store.ENDS]
    )
    folder.mkdir(parents=True, exist_ok=False)
    copy(src / "initial.npz", folder / "initial.npz", info["initial"])
    forcing = store.saved(folder / "forcing.npz", weather)
    manifest = publish(
        folder,
        "inputs",
        dict(
            site=site,
            source=pin,
            first_year=1961,
            years=50,
            initial=info["initial"],
            nominal=start["params"].tolist(),
            ARJV=float(start["site"].arjv),
            co2=[v["co2"] for v in info["years"]],
            forcing=forcing,
        ),
    )
    restored, _ = live.inputs(folder, manifest)
    store.equal(pkg.flatten(restored), pkg.flatten(live.Case(**start, days=days)))
    return manifest


def export(root, folder, cohort, model, digest):
    import jax

    p, norm, stamp = fit.weights(root, cohort, model, pin=digest)
    src = run.successful(root, cohort, model, "joint") / fit.ck.name(stamp["step"])
    folder.mkdir(parents=True, exist_ok=False)
    copy(src / "network.npz", folder / "network.npz", stamp["weights"])
    manifest = publish(
        folder,
        "model",
        dict(model=model, cohort=cohort, parameters=fit.cost.COUNTS[model], network=stamp["weights"], fit=stamp),
    )
    q, scale, _ = live.weights(folder, manifest)
    jax.tree.map(np.testing.assert_array_equal, (p, norm), (q, scale))
    return manifest


def command(args):
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    folder = args.root / run.OUT / "standalone"
    if args.example:
        verify(not (args.model or args.cohort or args.fit), "example only")
        key = SITE
        pin = example(args.root, folder / key)
    else:
        verify(args.model and args.cohort and args.fit, "expected final joint stage and cohort")
        key = args.cohort + "-" + args.model
        pin = export(args.root, folder / key, args.cohort, args.model, args.fit)
    print(key, pin, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--model", choices=tuple(fit.cost.COUNTS))
    parser.add_argument("--cohort", choices=("P1", "P3"))
    parser.add_argument("--fit")
    command(parser.parse_args())
