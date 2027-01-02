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
    require(os.environ["D18_REF"] == rec["commit"], "mirror identity")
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
    project_read = (here, base, shared, rt / "toolchains", old / "routes", old / "fit-01")
    fixed = here.parent == rt / "transfer/hybrid-d18-eval-01"
    if fixed:
        # Limit this run to the pre-registered artifacts. No D17 online data or optimizer state.
        project_read = project_read[:4]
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
    if mode == "check":
        require(not gpu and not os.environ["SLURM_JOB_ID"], "only a CPU preflight")
        from research.monthly_coarse_graining.d18 import candidate, process

        require(len(candidate.PILOT) == 8 and len(process.metrics.SITES) == 6, "setup")
        print("direct exec OK", rec["commit"], sys.prefix, jax.devices()[0].device_kind)
        return
    fit = mode in ("fit-check", "fit-smoke", "fit-three")
    require(fit == (here.parent == rt / "transfer/hybrid-d18-fit-01"), "wrong release namespace")
    if fit:
        require(gpu == (mode == "fit-three") == bool(os.environ["SLURM_JOB_ID"]), "wrong execution lane")
        if gpu:
            require(here.name == "r01" and dest.name == "run-01", "only the registered fit")
    forecasts = mode in ("pair", "best", "later")
    if fixed:
        from research.monthly_coarse_graining.d18 import eval_pins

        require(mode in ("eval-check", "eval-smoke", "eval-full"), "forward only")
        require(gpu == (mode == "eval-full") == bool(os.environ["SLURM_JOB_ID"]), "wrong eval platform")
        if gpu:
            require(here.name in ("r01", "r02") and dest.name == here.name + "-full", "invalid evaluation path")
        allow.update(eval_pins.FIT / k for k in eval_pins.PINS)
    groups = ("train", "validation") if fixed or mode == "fit-three" else ("validation",) if forecasts else ("train",)
    shards = set()
    for group in groups:
        items = route.read(old / "routes", group, source.RELEASE)
        for row in items.values():
            shards.add(route.ROOTS[row["archive"]][0] / row["row"]["path"])
    allow.update(shards)
    if fixed:
        require(len(shards) == 602, "train/validation domain")
    receipt = dict(
        overlay=rec["commit"],
        base=p["overlay"],
        mode=mode,
        jax=jax.__version__,
        device=jax.devices()[0].device_kind,
        job=os.environ.get("SLURM_JOB_ID", ""),
    )
    if mode not in ("fit-check", "eval-check"):
        if dest.exists():
            require(mode == "fit-three" and json.loads((dest / "runtime.json").read_bytes()) == receipt, "occupied")
        else:
            dest.mkdir(mode=0o700)
            (dest / "runtime.json").write_text(json.dumps(receipt))
    print("runtime", receipt, flush=True)
    if fixed:
        from research.monthly_coarse_graining.d18 import eval_forward as module
    elif fit:
        from research.monthly_coarse_graining.d18 import fit as module
    elif mode.startswith("replay"):
        from research.monthly_coarse_graining.d18 import replay as module
    elif mode in ("candidate", "candidate-roll", "pilot", "trace", "repair"):
        from research.monthly_coarse_graining.d18 import candidate as module
    else:
        from research.monthly_coarse_graining.d18 import process as module
    for key, item in sys.modules.copy().items():
        path = getattr(item, "__file__", None)
        if path and key.startswith(("research.", "jax_orchidee")):
            parent = here if ".d18" in key else base if ".d17" in key else core
            require(Path(path).is_relative_to(parent), "unbound module " + str(path))
    module.main(mode, dest)
    print("finished", mode, len(shards.intersection(map(Path, seen))), "shards", flush=True)


if __name__ == "__main__":
    main()
