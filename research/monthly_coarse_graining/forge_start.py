"""Bind benchmark weights and Adam leaves by bytes, independent of OS math libraries."""

import sys

import numpy as np

from . import forge_pool as spec
from . import forge_runtime as runtime
from . import joint_common as jc
from . import shared_fit, teacher50_store
from .delivery_capture import verify


def initial(arm, stage, data):
    from . import forge_method, forge_steps

    p = forge_method.initialize(arm)
    return p, forge_steps.optimizer(stage).init(p), spec.norm(data)


def write(a):
    verify(sys.platform == "win32" and a.platform == "cpu", "Windows ORCJAX reference only")
    _, _, data, info = runtime.start(a, "forge_start")
    dest = a.root / spec.OUT / "initial"
    dest.mkdir()
    runs = {}
    for arm in spec.ARMS:
        for stage in ("P", "J"):
            key = arm + "-" + stage
            value = initial(arm, stage, data)
            path = dest / (key + ".npz")
            digest = shared_fit.save_tree(path, value)
            check = shared_fit.load_tree(path, digest, value)
            token = jc.fingerprint(value)
            verify(jc.fingerprint(check) == token, "serialized initial")
            runs[key] = dict(values=token, archive=digest)
            print(key, token, flush=True)
    runtime.finish(info)
    print(teacher50_store.seal(dest, dict(runtime=info, starts=runs)), flush=True)


def exact(a, data, pin):
    import jax

    dest = a.root / spec.OUT / "initial"
    r, archive = teacher50_store.sealed(dest, pin)
    verify(r["runtime"]["source"] == spec.source(*runtime.METHOD, "forge_start"), "initial implementation")
    verify(r["runtime"]["dataset"] == spec.catalog(a.root)[1], "initial dataset")
    key = a.arm + "-" + a.stage
    local = initial(a.arm, a.stage, data)
    values = r["starts"][key]
    restored = shared_fit.load_tree(dest / (key + ".npz"), values["archive"], local)
    # Keep normalization on host and exact on both sides.
    p, opt, norm = restored
    verified = (p, opt, jax.device_get(norm))
    verify(jc.fingerprint(verified) == values["values"], "initial bytes changed")
    diffs = {}
    for (path, x), y in zip(jax.tree.leaves_with_path(local), jax.tree.leaves(verified), strict=True):
        left, right = np.asarray(x), np.asarray(y)
        if not np.array_equal(left, right):
            diffs[jax.tree_util.keystr(path)] = dict(
                count=int((left != right).sum()),
                max_abs=float(np.max(np.abs(left - right))),
            )
    return verified, dict(local_seed_digest=jc.fingerprint(local), from_local=diffs, receipt=archive)


if __name__ == "__main__":
    write(runtime.parser(__doc__).parse_args())
