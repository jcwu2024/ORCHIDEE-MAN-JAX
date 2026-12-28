"""Common identity and device controls. Start before importing differentiable kernels."""

import argparse
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import psutil

from . import forge_pool as spec
from .delivery_capture import verify

METHOD = ("forge_pool", "forge_runtime", "forge_method", "forge_steps")


def utc():
    return datetime.now(timezone.utc).isoformat()


def parser(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--platform", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--cpus", nargs="+", type=int, default=[14])
    return p


def start(a, *scripts):
    proc = psutil.Process()
    verify(a.cpus and len(set(a.cpus)) == len(a.cpus), "affinity")
    proc.cpu_affinity(a.cpus)
    verify(sorted(proc.cpu_affinity()) == sorted(a.cpus), "unstable affinity")
    before = None
    if a.platform == "gpu":
        from .training_timing import gpu_state

        before = gpu_state()
        verify(
            sys.platform == "linux"
            and os.getenv("XLA_PYTHON_CLIENT_PREALLOCATE") == "false"
            and 0 < float(os.environ["XLA_CLIENT_MEM_FRACTION"]) <= 0.25,
            "local WSL with a bounded, non-preallocated pool required",
        )
    import jax
    import jaxlib
    import numpy as np
    import optax

    import jax_orchidee
    from jax_orchidee.runners.run_identity import _source_digest

    from . import teacher50_store as store

    device = jax.devices()[0]
    package = _source_digest()
    module = Path(jax_orchidee.__file__).resolve()
    verify(
        package == store.PACKAGE
        and module.parents[1] == spec.HERE.parents[1] == Path.cwd().resolve()
        and jax.config.jax_enable_x64
        and not jax.config.jax_disable_jit
        and device.platform == jax.default_backend() == a.platform,
        "wrong tree, environment or device",
    )
    if sys.platform == "win32":
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        verify(
            subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip() == spec.PHYSICS,
            "unexpected physical tree",
        )
    else:
        head = os.environ["ORCHIDEE_BENCH_GIT"]
    verify(len(head) == 40 and all(x in "0123456789abcdef" for x in head), "missing checkout")
    r, pin = spec.catalog(a.root)
    # The one-time writer is not invoked by training. Its own hash remains in the sealed dataset.
    providers = {k: v for k, v in r["source"].items() if k != "forge_prepare"}
    verify(spec.source(*providers) == providers, "teacher implementation mismatch")
    env = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("JAX_", "XLA_", "CUDA_VISIBLE", "PJRT_", "OMP_", "MKL_", "OPENBLAS_"))
    }
    info = dict(
        timestamp=utc(),
        git=head,
        package=package,
        physics=spec.PHYSICS,
        protocol=spec.PROTOCOL,
        dataset=pin,
        cpus=a.cpus,
        python=sys.executable,
        module=str(module),
        system=platform.platform(),
        version=platform.python_version(),
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        numpy=np.__version__,
        optax=optax.__version__,
        device=device.device_kind,
        backend=device.platform,
        x64=True,
        source=spec.source(*METHOD, *scripts),
        command=sys.argv,
        environment=env,
        initial_gpu=before,
    )
    print("environment", head, sys.executable, module, device, a.cpus, pin, flush=True)
    return proc, device, r, info


def finish(info):
    verify(spec.source(*info["source"]) == info["source"], "source changed during run")
    if info["backend"] == "gpu":
        from .training_timing import gpu_state

        info["final_gpu"] = gpu_state()
    info["finished"] = utc()
