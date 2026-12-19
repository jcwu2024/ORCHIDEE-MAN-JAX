"""Water-replay timing with consumed surface exchange outputs materialized."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

from . import retained_joint_compare as compare
from .delivery_capture import sha
from .retained_joint import installed

# Original inputs to the water solve; all actually consumed by a water
# surrogate or the remaining physical exchange ledger.
WATER_INPUTS = (
    "transpir", "transpot", "vevapnu", "vevapnu_pft", "vevapwet",
    "vevapsno", "vevapflo", "evapot", "evapot_corr", "temp_sol_new", "pgflux",
)
EXCHANGE_OUTPUTS = (
    "gpp", "rstruct", "vbeta3", "vbeta3pot", "vbeta2", "vbeta4_pft",
)


def guard(values, fields):
    import jax.numpy as jnp
    from jax.experimental import checkify

    for name in fields:
        checkify.check(jnp.all(jnp.isfinite(values[name])),
                       f"retained module interface is nonfinite: {name}")


@contextmanager
def guarded_installed(tape=None, stages=()):
    from jax_orchidee.driver import orchestration as driver

    with installed(tape=tape, stages=stages):
        if "water" not in stages:
            yield
            return
        water = driver.run_hydrol_first_step_module_from_precall
        exchange = driver.run_pft14_local_enerbil_precall_from_first_step_precall

        def read_water(precall, **kwargs):
            guard(precall.payload, WATER_INPUTS)
            return water(precall, **kwargs)

        def live_exchange(*a, **kw):
            result = exchange(*a, **kw)
            guard(result.result.payload.payload, EXCHANGE_OUTPUTS)
            return result

        driver.run_hydrol_first_step_module_from_precall = read_water
        driver.run_pft14_local_enerbil_precall_from_first_step_precall = live_exchange
        try:
            yield
        finally:
            driver.run_hydrol_first_step_module_from_precall = water
            driver.run_pft14_local_enerbil_precall_from_first_step_precall = exchange


def run(args):
    original = compare.installed
    compare.installed = guarded_installed
    try:
        compare.run(args)
    finally:
        compare.installed = original
    (args.output / "guards.json").write_text(json.dumps(
        dict(script=sha(Path(__file__).read_bytes()), water_inputs=WATER_INPUTS,
             exchange_outputs=EXCHANGE_OUTPUTS), indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "output", "capture"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("--cpu", default=8, type=int)
    p.add_argument("--days", default=6, type=int, choices=range(1, 7))
    p.add_argument("--repeats", default=7, type=int)
    a = p.parse_args()
    a.variants = ["ordinary", "water_replay"]
    run(a)
