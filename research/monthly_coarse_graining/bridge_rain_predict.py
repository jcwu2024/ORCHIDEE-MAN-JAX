"""Strict and signed standalone B20 public predictors with the original daily audits."""

import jax
import numpy as np

from . import bridge_rain as rain
from . import compact_package, daily_run, signed_audit
from .delivery_capture import verify

SOURCES = (
    "bridge_rain",
    "bridge_rain_predict",
    "rooted_model",
    "signed_rooted",
    "rooted_boundary",
    "daily_boundary",
    "daily_canopy",
    "daily_reduced",
    "negative_gpp",
    "signed_audit",
    "daily_run",
)
SEGMENT = 1095


def strict(site, state, params, days, p, norm, flags):
    return rain.block(site, state, params, days, p, norm, flags, signed=False)


class Predictor:
    def __init__(self, p, norm, mode, builds, is_strict):
        verify(mode in rain.MODES, "B20 prediction inputs")
        self.values = (p, norm, rain.flags(mode))
        self.compiler = signed_audit.Compiler(builds)
        self.strict = is_strict

    def __call__(self, case, params):
        initial = rain.begin(self.values[0], case.state)
        if self.strict:
            state = initial
            parts, times = [], []
            for i in range(0, len(case.days.end_clock), SEGMENT):
                days = jax.tree.map(lambda x: x[i : i + SEGMENT], case.days)
                (state, daily), timing = self.compiler.run(
                    "rain_strict", strict, case.site, state, params, days, *self.values
                )
                parts.append(jax.device_get(daily))
                times.append(timing)
            fields = compact_package.flatten(jax.tree.map(lambda *a: np.concatenate(a), *parts))
            extra = dict(segments=len(parts), samples=[{k: sum(t[k] for t in times) for k in ("cpu_s", "wall_s")}])
        else:
            (state, daily), timing = self.compiler.run(
                "rain_signed", rain.integrate, case.site, case.state, params, case.days, *self.values
            )
            fields = compact_package.flatten(jax.device_get(daily))
            extra = dict(timing=timing)
        final = jax.device_get(state)
        verify(
            np.isfinite(final.memory).all()
            and final.memory.shape == (rain.PACKED,)
            and (final.memory[48:] >= 0).all()
            and (self.values[-1][0] or not final.memory[48:].any()),
            "B20 complete rainfall restart",
        )
        return final, fields, dict(**daily_run.audit(fields, jax.device_get(initial), final), **extra)


def predictors(p, norm, mode, builds):
    return {k: Predictor(p, norm, mode, builds, k == "strict") for k in ("strict", "signed")}
