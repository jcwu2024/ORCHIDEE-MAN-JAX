"""Development ablation: how much inversion error comes from baseline bias?

Recompute at the original parameters before opening either synthetic target.
The two diagnostic estimators use one physical projection, optionally with
four physical derivatives. Neither is a standalone forecast nor a change
to the daily model. Physical replay is always uncorrected.
"""

import argparse
import sys
from time import perf_counter, process_time

import numpy as np

from . import daily_inverse as inverse
from . import shared_inverse as harness
from .compact_run import execute
from .delivery_capture import verify


def align(q, estimates, baseline, reference, match_slope):
    """Adjust projected measurements, with a consistent derivative in multiplier coordinates."""
    value, jac = map(np.asarray, estimates)
    base, j0 = map(np.asarray, baseline)
    target = np.asarray(reference[0])
    result = target + (value - base)
    if match_slope:
        diff = np.asarray(reference[1]) - j0
        result = result + diff @ (np.asarray(q) - 1.0)
        jac = np.asarray(reference[1]) + (jac - j0)
    return result, jac


class Offset(harness.Daily):
    name = "baseline_aligned"
    sources = harness.SOURCES + ("relative_inverse",)
    match_slope = False

    def prepare(self, case, days):
        import jax

        model, times = super().prepare(case, days)
        q0 = np.ones(4)
        baseline, times["daily_anchor"] = model(q0)
        values = jax.block_until_ready(jax.device_put((case.site, case.state, case.params, days)))

        def projection(q, *args):
            return inverse.observe(inverse.physical(q, *args))

        function = inverse.matrix(inverse.physical) if self.match_slope else projection
        exe, times["physical_anchor_build"] = self.cache.get(self.name, function, q0, *values)
        output, times["physical_anchor"] = execute(exe, q0, *values)
        ref = output if self.match_slope else (output, None)
        verify(np.isfinite(ref[0]).all() and (not self.match_slope or np.isfinite(ref[1]).all()), "physical anchor")
        times["hybrid_obs"] = np.asarray(baseline[0]).tolist()
        times["hybrid_jacobian"] = np.asarray(baseline[1]).tolist()
        times["physical_obs"] = np.asarray(ref[0]).tolist()
        if self.match_slope:
            times["physical_jacobian"] = np.asarray(ref[1]).tolist()

        def call(q):
            t, c = perf_counter(), process_time()
            value, _ = model(q)
            result = align(q, value, baseline, ref, self.match_slope)
            return result, dict(cpu_s=process_time() - c, wall_s=perf_counter() - t)

        return call, times


class Tangent(Offset):
    name = "baseline_and_tangent_aligned"
    match_slope = True


def options():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--order", type=int, choices=(0, 1), required=True)
    config, rest = parser.parse_known_args()
    original = sys.argv
    try:
        sys.argv = [original[0], *rest]
        args = harness.options()
    finally:
        sys.argv = original
    verify(args.development, "development evidence only")
    return args, (Offset if config.order == 0 else Tangent)


if __name__ == "__main__":
    harness.run(*options())
