"""Clock-indexed replay and perturbation invariants."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.retained_joint import Tape, restore, select_fields
from research.monthly_coarse_graining.retained_joint_gradient import loss, scaled_parameters


class Sample(NamedTuple):
    current: object
    intermediate: object
    provenance: object


def test_tape_indexes_actual_step_and_keeps_metadata():
    v = Sample(None, None, ("source",))
    _, tree = jax.tree.flatten(Sample(0, None, ("source",)))
    # Dynamic row values correspond to local tsteps 48 and 49.
    tape = {"example": (tree, (0,), (None, "source"), (np.array([1.5, 3.0]),))}
    projected = select_fields(v, ("provenance",))
    assert projected == v
    replay = jax.jit(lambda step: restore(tape, "example", step).current)
    np.testing.assert_array_equal(replay(48), 1.5)
    np.testing.assert_array_equal(replay(49), 3.0)
    assert restore(tape, "example", 49).provenance == ("source",)


def test_capture_rejects_duplicate_or_missing_source_rows():
    tape = Tape()
    tree = jax.tree.structure((0.,))
    tape.structures["water"] = tree, (0,), (None,)
    tape.record("water", 48, 1.)
    with pytest.raises(ValueError):
        tape.record("water", 48, 2.)
    with pytest.raises(ValueError):
        tape.finish(1)


class Params(NamedTuple):
    vcmax25: object
    maint_resp_slope: object
    alloc_min: object
    residence_time: object


def test_physical_parameter_directions_are_independent():
    x = jnp.arange(1.0, 15.0)
    p = Params(x, jnp.stack((x, x), axis=-1), x, x)
    for i in range(4):
        q = jnp.ones(4).at[i].set(2)
        out = scaled_parameters(p, q)
        for j, (before, after) in enumerate(zip(p, out, strict=True)):
            expected = np.array(before)
            if i == j:
                expected[13] *= 2
                if j == 1:
                    expected[13, 1] /= 2
            np.testing.assert_array_equal(after, expected)


def test_loss_has_known_primal_and_tangent():
    target = jnp.array([[2., 4.]])
    scale = jnp.array([1., 2.])
    prediction = jnp.array([[3., 6.]])
    value, delta = jax.jvp(lambda m: loss(m, target, scale), (prediction,), (jnp.ones_like(prediction),))
    np.testing.assert_allclose(value, .5)
    np.testing.assert_allclose(delta, .75)
