"""Strict and signed standalone B17 public predictors with the original daily audits."""

import jax
import numpy as np

from . import bridge_lag as lag
from . import compact_package, daily_run, signed_audit
from .delivery_capture import verify

SOURCES = (
    "bridge_lag",
    "bridge_lag_predict",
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


def strict(site, state, params, days, p, norm, use_canopy):
    return lag.block(site, state, params, days, p, norm, use_canopy, signed=False)


class Predictor:
    def __init__(self, p, norm, mode, builds, is_strict):
        verify(mode in lag.MODES, "B17 prediction inputs")
        self.values = (p, norm, np.bool_(mode == "canopy"))
        self.compiler = signed_audit.Compiler(builds)
        self.strict = is_strict

    def __call__(self, case, params):
        initial = lag.begin(self.values[0], case.state)
        if self.strict:
            state = initial
            parts, times = [], []
            for i in range(0, len(case.days.end_clock), SEGMENT):
                days = jax.tree.map(lambda x: x[i : i + SEGMENT], case.days)
                (state, daily), timing = self.compiler.run(
                    "lag_strict", strict, case.site, state, params, days, *self.values
                )
                parts.append(jax.device_get(daily))
                times.append(timing)
            fields = compact_package.flatten(jax.tree.map(lambda *a: np.concatenate(a), *parts))
            extra = dict(segments=len(parts), samples=[{k: sum(t[k] for t in times) for k in ("cpu_s", "wall_s")}])
        else:
            (state, daily), timing = self.compiler.run(
                "lag_signed", lag.integrate, case.site, case.state, params, case.days, *self.values
            )
            fields = compact_package.flatten(jax.device_get(daily))
            extra = dict(timing=timing)
        final = jax.device_get(state)
        verify(np.isfinite(final.memory).all() and final.memory.shape == (lag.PACKED,), "B17 packed final state")
        return final, fields, dict(**daily_run.audit(fields, jax.device_get(initial), final), **extra)


def predictors(p, norm, mode, builds):
    return {k: Predictor(p, norm, mode, builds, k == "strict") for k in ("strict", "signed")}
