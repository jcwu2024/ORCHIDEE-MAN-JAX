"""Isolate the water-only compile constant in an isolated D2 diagnostic process.

The ordinary site, weather, heat and state arrays remain dynamic. Never install
these comparison hooks in an application, training process or native worker.
"""

from unittest.mock import patch

from . import multisoil_common as common
from . import multisoil_specialize as test
from .delivery_capture import verify

SOURCES = (*test.SOURCES, "multisoil_water_probe")


def run(args, report):
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import compact_water as water

    verify(args.site == test.control.OLD_SITE and report["njsc"] == 2, "D2 only")
    step, moisture = water.step, water.moisture_diagnostics

    def code(njsc):
        checkify.check(jnp.all(njsc == 2), "wrong soil")
        return jnp.array([2])

    def water_only(config, state, exchange, proposal=None, *, njsc):
        return step(config, state, exchange, proposal, njsc=code(njsc))

    def diagnostics(config, mc, last_roots, under, njsc):
        return moisture(config, mc, last_roots, under, code(njsc))

    # Retain the original D2 thermal lookup and the explicit static water
    # lookup from the original compact_water._physical and moisture_diagnostics.
    with (
        patch.object(test, "fixed", lambda fn, cls: fn),
        patch.object(water, "step", water_only),
        patch.object(water, "moisture_diagnostics", diagnostics),
    ):
        test.run(args, report)


if __name__ == "__main__":
    common.job(common.parser(__doc__).parse_args(), "waterprobe", SOURCES, run)
