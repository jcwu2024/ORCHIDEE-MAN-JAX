"""Export the D4 terminal model on the existing public runtime and check its 50-year derivative."""

from pathlib import Path

import numpy as np

from . import growth_eval as evaluation
from . import growth_run, large_speed
from . import large_export as export
from . import large_runtime as live
from . import large_runtime_check as replay
from .delivery_capture import sha, verify

SOURCES = tuple(dict.fromkeys((
    *evaluation.SOURCES, "large_runtime", "large_export", "large_runtime_check", "large_speed",
    "large_inference", "growth_runtime", "growth_runtime_check",
)))
RUNTIME_PIN = "c7ba5115d8b6acc6a1706be06ac976ddc4de31fff855fc4b21f79427fef7dd89"


def existing_runtime():
    import json

    here = Path(__file__).resolve().parent
    identity = json.loads(export.store.origin.verified(here / "LARGE_RUNTIME_MANIFEST.json", RUNTIME_PIN))
    verify(identity["station"] == replay.EXAMPLE and identity["source_results"] == evaluation.plan.D3, "D3 replay identity")
    for k, digest in identity["files"].items():
        verify(sha((here / k).read_bytes()) == digest, "changed runtime: " + k)
    return identity


def work(args, record):
    import jax

    existing_runtime()
    p, norm, _, stamp = evaluation.end_weights(args.root, args.model, args.fit)
    model = stamp["model"]
    src = growth_run.successful(args.root, model, "fit") / evaluation.ck.name(evaluation.cont.OFFSET)
    folder = args.output / "model"
    folder.mkdir()
    export.copy(src / "network.npz", folder / "network.npz", stamp["weights"])
    manifest = export.publish(folder, "model", dict(
        model=model, cohort="P3", parameters=live.COUNTS[model], network=stamp["weights"], fit=stamp,
    ))
    restored, scale, _ = live.weights(folder, manifest)
    jax.tree.map(np.testing.assert_array_equal, (p, norm), (restored, scale))
    case, digest = live.inputs(args.root / replay.OUT / replay.EXAMPLE, replay.INPUT_DIGEST)
    record.update(
        fit=stamp, package=manifest, source_manifest=RUNTIME_PIN, site=replay.EXAMPLE,
        inputs=digest, bytes=sum(f.stat().st_size for f in folder.iterdir()),
    )
    # Same signed and strict forward measurements, signed VJP/JVP and direction as D3.
    record["speed"] = speed = large_speed.measure(case, restored, scale)
    for mode in ("strict", "signed"):
        for name, result in speed[mode].items():
            if name in ("forward", "reverse", "jvp") and result["status"] == "failed":
                verify(result.get("phase") != "build", "compilation failed for " + mode + "/" + name)
    print(args.model, manifest, speed["status"], speed["strict"]["status"], flush=True)


if __name__ == "__main__":
    parser = growth_run.options(__doc__, evaluation.NEW)
    parser.add_argument("--fit", required=True)
    growth_run.job(parser.parse_args(), "runtime", SOURCES, work)
