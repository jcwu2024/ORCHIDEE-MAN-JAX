"""Isolated entry with read-only whitelists for the old fit, sources and assigned shards."""

import hashlib
import json
import os
import sys
from pathlib import Path


def require(valid, msg):
    if not valid:
        raise RuntimeError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    here = Path.cwd()
    require(sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize, "isolated python")
    rec = json.loads((here / "registration.json").read_bytes())["release"]
    require(os.environ["D19_REF"] == rec["commit"], "mirror identity")
    require(str(here) == rec["path"] and sha((here / "checks.sha256").read_bytes()) == rec["checks"], "overlay")
    base = Path(rec["base"])
    raw = (base / "registration.json").read_bytes()
    require(sha(raw) == "be3afbaec275509db6edcbcd3969c0511e7e375c506b27c587d6cf2fbad14601", "parent")
    p = json.loads(raw)["release"]
    require(
        os.environ["ORCHIDEE_BENCH_GIT"] == p["overlay"] == rec["parent_sha"] and sys.prefix == p["environment"],
        "stack",
    )
    core = Path(p["sources"])
    shared = Path(p["runtime"])
    rt = here.parents[2]
    old = rt / "outputs/research/hybrid-d17-20261231"
    out = Path(os.environ["ORCHIDEE_OUTPUT_ROOT"])
    mode = sys.argv[1]
    dest = Path(sys.argv[2])
    require(str(out) == rec["output"] and dest.parent == out and dest.resolve() == dest, "output root")
    require(not {"PYTHONPATH", "PYTHONHOME", "LD_PRELOAD"} & set(os.environ) and "" not in sys.path, "environment")
    sys.path[:0] = [str(here), str(base), str(core), str(shared / "python")]
    allow = set()
    project_read = (here, base, shared, rt / "toolchains")
    for leaf in (
        "routes/receipt.json",
        "routes/train.json.gz",
        "routes/validation.json.gz",
        "fit-01/normalization.json",
        "fit-01/binding.json",
    ):
        allow.add(old / leaf)
    seen = set()

    def watch(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        name = os.path.abspath(os.fsdecode(args[0]))
        if not name.startswith(str(rt) + "/"):
            return
        write = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        if not write and name in seen:
            return
        path = Path(name).resolve()
        if path.is_relative_to(out):
            return
        require(
            not write and (any(path.is_relative_to(x) for x in project_read) or (path in allow and str(path) == name)),
            "out-of-scope project access " + str(path),
        )
        seen.add(name)

    sys.addaudithook(watch)
    import jax
    import jaxlib

    # Match the r15 entry on the registered 0.4.38 stack, without patching the venv.
    if not hasattr(jax, "enable_x64"):
        jax.enable_x64 = jax.experimental.enable_x64

    from research.monthly_coarse_graining.d17 import route, source

    require(
        jax.__version__ == jaxlib.__version__ == "0.4.38" and jax.config.jax_enable_x64 and len(jax.devices()) == 1,
        "backend",
    )
    gpu = os.environ["JAX_PLATFORMS"] == "cuda"
    require(("V100" in jax.devices()[0].device_kind) if gpu else jax.default_backend() == "cpu", "device")
    from research.monthly_coarse_graining.d18 import eval_pins

    allow.update(
        eval_pins.FIT / name for name in ("binding.json", "epoch-02.npz", "epoch-02.json", "validation-02.json")
    )
    require(
        here.parent == rt / "transfer/hybrid-d19-fit-01"
        and mode in ("check", "physics", "parity", "smoke", "gpu", "fit", "forecast", "verify"),
        "D19 release",
    )
    paid = mode == "fit"
    require(paid == bool(os.environ["SLURM_JOB_ID"]) and gpu == (mode in ("gpu", "fit")), "platform")
    if paid:
        require(
            here.name == "r01" and dest.name == "run-01" and os.environ["SLURM_JOB_PARTITION"] == "gnall",
            "fit location",
        )
    else:
        require(dest.name == here.name + "-" + mode, "new test directory")
    groups = ("train", "validation") if paid or mode == "verify" else ("train",)
    shards = set()
    for group in groups:
        items = route.read(old / "routes", group, source.RELEASE)
        if group == "validation" and not paid:
            # Two scoring windows from the first validation station, without a trajectory or optimization.
            from research.monthly_coarse_graining.d17 import split

            sample = split.groups()["validation"][0]
            items = {sample: items[sample]}
        for row in items.values():
            shards.add(route.ROOTS[row["archive"]][0] / row["row"]["path"])
    allow.update(shards)
    require(len(shards) == (602 if paid else 536 if mode == "verify" else 535), "assigned shards")
    if mode == "check":
        from research.monthly_coarse_graining.d19 import (
            campaign,
            data,
            driver_control,
            fit,
            plan,
            preflight,
            selection,
            spec,
            stream,
        )

        vector, norm, result = data.parent()
        runner = stream.Runner(vector, norm, plan.BATCH)
        cfg = fit.protocol("fit", runner)
        selection.baseline(result)
        from research.monthly_coarse_graining.d17 import train

        print("CPU gate readback", preflight.check_paired(train.recover(out / "r83-smoke/smoke.json")["rows"][0]))
        print("controller", driver_control.verify(result))
        print("ready", spec.PIN, vector.shape, len(plan.order(4)), result["score"], cfg["fresh"], campaign.run.__name__)
        return
    receipt = dict(
        overlay=rec["commit"],
        base=p["overlay"],
        mode=mode,
        jax=jax.__version__,
        device=jax.devices()[0].device_kind,
        job=os.environ.get("SLURM_JOB_ID", ""),
    )
    if dest.exists():
        require(paid and json.loads((dest / "runtime.json").read_bytes()) == receipt, "occupied")
    else:
        dest.mkdir(mode=0o700)
        (dest / "runtime.json").write_text(json.dumps(receipt))
    print("runtime", receipt, flush=True)
    if mode in ("physics", "parity"):
        from research.monthly_coarse_graining.d19 import controls as module
    else:
        from research.monthly_coarse_graining.d19 import fit as module
    for key, item in sys.modules.copy().items():
        path = getattr(item, "__file__", None)
        if path and key.startswith(("research.", "jax_orchidee")):
            parent = here if (".d18" in key or ".d19" in key) else base if ".d17" in key else core
            require(Path(path).is_relative_to(parent), "unbound module " + str(path))
    module.main(mode, dest)
    print("finished", mode, len(shards.intersection(map(Path, seen))), "shards", flush=True)


if __name__ == "__main__":
    main()
