"""Separate candidate and disposable checks. Historical files are never opened for writing."""

import fcntl
import os

import jax
import numpy as np

from ..d17 import c_config, engine, isolation, route, source, split, train
from ..d17 import plan as d17
from ..d17.split import require
from ..d18 import stability
from . import data, plan, spec, stream
from . import state as fs


def protocol(mode, runner):
    require(
        int(runner.initial.step) == 0 and all(np.all(np.asarray(x) == 0) for x in runner.initial[1:3]), "AdamW reset"
    )
    require(stability.WATER_DAYS == 1 and stability.CARBON_DAYS == 365 and engine.DECAY == 1e-4, "parent update")
    orders = [plan.order(i) for i in range(1, plan.EPOCHS + 1)]
    require(all(len(o) == 170 and len(o[-1]) == 23 for o in orders), "epoch geometry")
    require(jax.config.jax_enable_x64 and c_config.WEIGHTS == (0.2,) * 5, "precision and loss")
    require(
        fs.stamp(runner.initial) == "7dba89cf5e7aff101e8ceb89b5d8306bb41324e4692ded52df8495d4cdea44bc",
        "D18-02 mapped plus fresh optimizer",
    )
    return dict(
        kind="D19-01" if mode == "fit" else "D19-discard",
        mode=mode,
        design=spec.PIN,
        smoke=list(spec.CASES) if mode == "smoke" else [],
        source=source.RELEASE,
        teacher=route.BIND,
        split=split.PIN,
        physical=route.BIND["physical"],
        code=os.environ["D19_REF"],
        parent=spec.BASE["pilot_parent"],
        source_weights=spec.BASE["weight_sha256"],
        source_step=340,
        stats=spec.BASE["norm_sha256"],
        scale=c_config.binding(),
        fresh=fs.stamp(runner.initial),
        architecture="D19",
        parameters=spec.WIDTH,
        lr=spec.PILOT["peak_lr"],
        decay=engine.DECAY,
        schedule="17 update warmup, cosine through 680",
        adam="new",
        epochs=plan.EPOCHS,
        seeds=spec.PILOT["shuffle_seeds"],
        orders=list(plan.PINS),
        batch=plan.BATCH,
        width=runner.size,
        evaluation_batch=1 if mode != "fit" else 16,
        readers=2,
        clip=1.0,
        policy=isolation.POLICY,
        water_days=1,
        carbon_days=365,
        update_days=1825,
        jax=jax.__version__,
        x64=True,
        device=jax.devices()[0].device_kind,
    )


def main(mode, home):
    require(mode in ("smoke", "forecast", "gpu", "verify", "fit"), "D19 mode")
    if mode == "fit":
        require(
            os.environ["SLURM_JOB_PARTITION"] == "gnall"
            and os.environ["SLURM_JOB_ID"]
            and "V100" in jax.devices()[0].device_kind
            and home.name == "run-01",
            "fit allocation",
        )
    else:
        require(not os.environ.get("SLURM_JOB_ID") and home.name.endswith("-" + mode), "trial isolation")
    vector, norm, archive = data.parent()
    runner = stream.Runner(vector, norm, 2 if mode == "smoke" else 1 if mode == "forecast" else plan.BATCH)
    binding = protocol(mode, runner)
    manifest = home / "binding.json"
    with (home / "fit.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            require(train.recover(manifest) == binding, "different weights, input or plan")
        else:
            require(not (home / "head.json").exists(), "restart missing binding")
            train.sealed(manifest, binding)
        db = data.Training()
        require(db.keys == d17.population(), "D17-C assignment")
        if mode == "fit":
            from .campaign import run

            run(home, db, runner, binding, archive)
            return
        from . import preflight

        if mode == "verify":
            result = preflight.verify(db, runner, archive, home)
        elif mode == "smoke":
            result = preflight.test_resume(home, db, runner, binding)
        elif mode == "forecast":
            result = preflight.forecast_case(db, runner)
        else:
            result = preflight.gpu_trial(db, runner)
        train.sealed(home / (mode + ".json"), dict(design=spec.PIN, **result))
