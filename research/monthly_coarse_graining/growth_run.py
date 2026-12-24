"""D4 local receipts. Separate every new run from the frozen D3 tree."""

import json
import re
import subprocess
import traceback
from pathlib import Path
from time import perf_counter, process_time

from . import growth_plan as plan
from . import large_run as d3
from .delivery_capture import verify

PROTOCOL = "8c00256f819c19fc9082a504498f1496ffd945c17bab959ccb5bc525f6358d76"
OUT = d3.OUT.parent / "growth_a9103e80"


def contract(root):
    d3.store.origin.verified(plan.HERE / "GROWTH_PROTOCOL.md", PROTOCOL)
    verify(plan.manifest()["contract"] == d3.contract(root), "D3 contract")
    return dict(protocol=PROTOCOL, d3=plan.D3)


def successful(root, model, stage):
    base = root / OUT / model
    found = [f for f in base.glob(stage + "-[0-9][0-9]") if (f / "complete.json").is_file()]
    verify(len(found) == 1, f"expected one completed {model} {stage} stage")
    return found[0]


def sealed(root, model, stage, sources, pin=None):
    folder = successful(root, model, stage)
    r, digest = d3.store.sealed(folder, pin)
    start = json.loads((folder / "inputs.json").read_bytes())
    verify(
        all(r[k] == v for k, v in start.items())
        and r["model"] == model and r["stage"] == stage
        and r["contract"] == contract(root) and r["source"] == d3.scripts(sources)
        and r["physics"] == d3.store.native.PHYSICS and r["runtime"]["source_sha256"] == d3.store.PACKAGE
        and r["runtime"]["x64"] and r["backend"] == "cpu",
        "changed D4 stage",
    )
    return folder, r, digest


def job(args, stage, sources, work):
    start = perf_counter(), process_time()
    verify(re.fullmatch(r"[0-9]{2}", args.attempt) and re.fullmatch("[a-z0-9-]+", args.model), "job name")
    parent = args.root / OUT / args.model
    verify(not any((f / "complete.json").is_file() for f in parent.glob(stage + "-[0-9][0-9]")), "already complete")
    folder = parent / f"{stage}-{args.attempt}"
    folder.mkdir(parents=True, exist_ok=False)
    args.output = folder
    proc = None
    r = dict(cohort="P3", model=args.model, stage=stage)
    try:
        proc, ident = d3.runtime(args)
        r.update(d3.identity(args), runtime=ident, contract=contract(args.root), source=d3.scripts(sources))
        verify(
            r["physics"] == d3.store.native.PHYSICS and ident["source_sha256"] == d3.store.PACKAGE
            and Path(r["module"]).resolve().parents[1] == plan.HERE.parents[1],
            "wrong physical code or checkout",
        )
        subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
        d3.write(folder / "inputs.json", r)
        work(args, r)
        verify(r["contract"] == contract(args.root) and r["source"] == d3.scripts(sources), "changed inputs")
        r.update(**d3.store.elapsed(start), peak_mib=proc.memory_info().peak_wset / 2**20)
        digest = d3.store.seal(folder, r)
        print("complete", args.model, stage, digest, r["wall_s"], r["cpu_s"], r["peak_mib"], flush=True)
    except BaseException as exc:
        r.update(**d3.store.elapsed(start), reason=str(exc), traceback=traceback.format_exc(), error_type=type(exc).__name__)
        if proc is not None:
            r["peak_mib"] = proc.memory_info().peak_wset / 2**20
        d3.write(folder / "failure.json", r)
        raise


def options(doc, choices):
    p = d3.argparse.ArgumentParser(description=doc)
    for name in ("root", "cache"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model", choices=choices, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--attempt", default="01")
    return p
