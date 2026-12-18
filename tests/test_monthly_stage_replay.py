"""Windows, error interventions, state hand-off and active-branch derivative checks."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining.causal_water import Soil, support
from research.monthly_coarse_graining.ledger_sensitivity import disturbances, support_trace
from research.monthly_coarse_graining.stage_replay import replay
from research.monthly_coarse_graining.water_ledger import Labels, settle


def test_day_six_complements_and_signs():
    names, errors = disturbances(9, 17)
    by_name = dict(zip(names, errors.swapaxes(0, 1), strict=True))
    np.testing.assert_array_equal(by_name["zero"], 0)
    np.testing.assert_array_equal(by_name["random+0.01"], -by_name["random-0.01"])
    for sign in ("+", "-"):

        def get(name):
            return by_name[f"{name}{sign}0.01"]

        np.testing.assert_array_equal(get("first6") + get("after6"), get("bias"))
        np.testing.assert_array_equal(get("only6")[:5], 0)
        np.testing.assert_array_equal(get("only6")[6:], 0)
        np.testing.assert_array_equal(get("only6")[5], float(sign + "0.01"))
        np.testing.assert_array_equal(get("face1_day6")[..., 1:], 0)
        np.testing.assert_array_equal(get("others_day6")[..., 0], 0)
        np.testing.assert_array_equal(get("face1_day6") + get("others_day6"), get("only6"))


def test_root_trace_preserves_transient_disagreement():
    reference = np.zeros((48, 11), bool)
    actual = reference.copy()
    reference[:, 8] = True
    actual[:, 8] = True
    actual[34, 8] = False
    assert support_trace(reference, actual) == dict(differing_steps=[35], end_layers=[9])


def test_replay_uses_last_computed_state_only_in_continuous_mode():
    class Record(NamedTuple):
        soil: Soil

    # Deliberately poison the next recorded inlet. A continuous run must ignore it.
    values = np.zeros((2, 48))
    f = {key: values.copy() for key in ("transpir", "potential", "frac_bare", "vegtot")}
    for key in ("dz", "inlet_mc", "inlet_roots", "inlet_us"):
        f[key] = np.zeros((2, 48, 11))
    f["inlet_us"][1, 0, 0] = 0.7
    labels = Labels(np.zeros((2, 48, 13)), None, None, None)

    def day(dz, state, *xs):
        us = state.us.copy()
        us[0] += 0.1
        new = Soil(state.mc, state.roots, us)
        # Only the nested soil.us field is used in entry alignment.
        return new, Record(Soil(None, None, np.broadcast_to(us, (48, 11))))

    for reset, expected in ((True, 0.7), (False, 0.1)):
        _, h = replay(f, values, labels, reset, day)
        np.testing.assert_allclose(h[:, 0], [0.0, expected])
        np.testing.assert_allclose(h[:, 1], [0.1, expected + 0.1])


def test_active_wet_branch_finite_difference():
    with jax.enable_x64():
        dz = jnp.r_[0.0, 1.955034214 * 2.0 ** jnp.arange(10)]
        soil, _ = support(jnp.full(11, 0.20), jnp.r_[0.0, jnp.full(10, 0.1)], dz, False)
        q = jnp.r_[0.7, jnp.linspace(0.02, 0.001, 10), 0.01, 0.45]
        dq = jnp.linspace(-0.05, 0.03, 13)

        def outputs(p):
            y = settle(dz, soil, 0.41, 0.03, p, 0.1, 0.3)
            return jnp.r_[y.soil.mc, y.runoff, y.drain, y.limit]

        _, d = jax.jvp(outputs, (q,), (dq,))
        for eps in (1e-4, 1e-5):
            fd = (outputs(q + eps * dq) - outputs(q - eps * dq)) / (2 * eps)
            np.testing.assert_allclose(fd, d, rtol=1e-6, atol=1e-10)
