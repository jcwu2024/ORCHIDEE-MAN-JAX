"""Checks at the shared starting weights, before any A/B/C divergence."""

import jax
import numpy as np
from jax.flatten_util import ravel_pytree

from .delivery_capture import verify
from .fit_water import direction_check
from .horizon_water import connections, objective


def equal(x, y):
    jax.tree.map(np.testing.assert_array_equal, x, y)


def select(x, indices):
    return jax.tree.map(lambda a: a[indices], x)


def finite_gradient(g):
    v = np.asarray(ravel_pytree(g)[0])
    verify(np.all(np.isfinite(v)) and np.linalg.norm(v) > 0, "zero or invalid weight gradient")
    return v


def at_start(params, norm, dz, blocks, ad, primal):
    """For B, the finite difference fixes the base run's predicted block starts.

    Differencing a continuous re-run would instead test the C gradient.
    """
    links = {name: connections(blocks, name) for name in "ABC"}
    obs, derivatives, report = {}, {}, {}
    for name in "ABC":
        (value, trace), grad = jax.device_get(ad(params, norm, dz, blocks.samples, links[name]))
        verify(np.isfinite(value) and np.max(trace.balance) < 1e-8 and not np.any(trace.failures), name)
        obs[name] = (value, trace)
        derivatives[name] = finite_gradient(grad)
        samples, link = blocks.samples, links[name]
        if name == "B":
            samples = samples._replace(dawn=trace.starts)
            link = links["A"]
        np.testing.assert_allclose(value, primal(params, norm, dz, samples, link), rtol=1e-11, atol=1e-12)
        check = direction_check(params, grad, lambda p: primal(p, norm, dz, samples, link))
        report[name] = dict(
            objective=float(value),
            gradient_norm=float(np.linalg.norm(derivatives[name])),
            direction=check,
            best_gap=min(t["gap"] for t in check["tests"]),
            blocks=trace.terms.tolist(),
        )
    equal(obs["B"], obs["C"])
    equal(select(obs["A"][1], blocks.first), select(obs["C"][1], blocks.first))
    equal(obs["A"][1].starts, blocks.samples.dawn)
    for name in "BC":
        trace = obs[name][1]
        i = np.flatnonzero(~blocks.first)
        equal(select(trace.starts, i), select(trace.ends, i - 1))
    report["cosines"] = {}
    for a, b in ("AB", "BC", "AC"):
        x, y = derivatives[a], derivatives[b]
        report["cosines"][a + b] = float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))
    return report


def functions():
    return jax.jit(jax.value_and_grad(objective, has_aux=True)), jax.jit(lambda *args: objective(*args)[0])
