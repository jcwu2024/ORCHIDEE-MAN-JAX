"""B24b objective and adjoint tests on small autonomous trajectories."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_leaf_fit as fit
from research.monthly_coarse_graining import bridge_leaf_objective as obj


def example():
    # Nonuniform opening thresholds with deliberate exact-boundary examples.
    edges = np.arange(21, dtype=np.float64) ** 2 / 100
    rng = np.random.default_rng(13)
    label = rng.uniform(0.05, 1.5, (5, 17))
    label[0, :3] = [edges[1], edges[-2], edges[-1] + 0.1]
    actual = label + rng.uniform(-0.02, 0.15, label.shape)
    actual[:, 0] = np.maximum(actual[:, 0], 0.0)
    return actual, label, edges


def test_exact_lower_edges_and_top_bin():
    import jax

    with jax.enable_x64(True):
        import jax.numpy as jnp

        table = jnp.arange(21, dtype=jnp.float64) / 10
        values = jnp.array([0.0, table[1], np.nextafter(float(table[2]), 0.0), table[-2], table[-1], 2.3])
        np.testing.assert_array_equal(obj.index(values, table), [0, 1, 1, 19, 19, 19])
        np.testing.assert_array_equal(obj.terms(values, values, values, values, table), [0.0, 0.0])


@pytest.mark.parametrize("name", tuple(obj.WEIGHTS))
def test_independent_leaf_adjoint_and_complete_gradient(name):
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        x, y, t = map(jnp.asarray, example())
        oracle = obj.numpy_terms(x, y, t, name)
        weights = jnp.asarray(obj.WEIGHTS[name], dtype=x.dtype)

        def one(a, b, c, d, base):
            return obj.contribution(obj.terms(a, b, c, d, t), base, weights)

        batch = jax.vmap(one, in_axes=(0, 0, None, None, 0))

        def objective(u):
            return batch(u, y, u[0], y[0], jnp.arange(5) == 0).mean()

        full = jax.grad(objective)(x)
        # Treat the recomputed base as an independent operand, then give it
        # the summed response cotangent exactly once in the last arm.
        g, adj = jax.grad(lambda a, c: batch(a, y, c, y[0], jnp.arange(5) == 0).sum(), (0, 1))(x, x[0])
        np.testing.assert_allclose(adj, oracle["adj"], atol=1.0e-12, rtol=0)
        np.testing.assert_allclose(g.at[0].add(adj) / 5, full, atol=1.0e-12, rtol=0)
        expected = weights[0] * oracle["level"].mean() + weights[1] * oracle["response"][1:].mean()
        assert float(objective(x)) == pytest.approx(float(expected), abs=1.0e-12)
        direction = jnp.asarray(np.random.default_rng(23).normal(size=x.shape))
        eps = 1.0e-7
        fd = (objective(x + eps * direction) - objective(x - eps * direction)) / (2 * eps)
        np.testing.assert_allclose(jnp.vdot(full, direction), fd, rtol=1.0e-7, atol=2.0e-9)


def test_response_invariance_and_bad_day_labels():
    x, y, t = example()
    x = y + np.linspace(0, 0.1, x.shape[1])[None, :]
    result = obj.numpy_terms(x, y, t, "leaf_pair")
    assert result["level"].mean() > 0 and np.max(result["response"]) < 1e-26
    with pytest.raises(ValueError):
        obj.numpy_terms(x, y[:, :-1], t, "leaf")
    with pytest.raises(ValueError):
        obj.numpy_terms(x, y, t[::-1], "leaf_pair")
    x[1, 1] = -1.0
    with pytest.raises(ValueError):
        obj.numpy_terms(x, y, t, "leaf")


def trial():
    x, y, t = example()
    data = obj.numpy_terms(x, y, t, "leaf_pair")
    value = 0.15 + data["level"].mean() + data["response"][1:].mean()
    values = np.column_stack([np.full(5, value), data["level"], data["response"], np.zeros(5), data["wrong_days"]])
    extra = {
        "obs": np.pad(x[..., None], ((0, 0), (0, 0), (6, 0))),
        "labels": np.pad(y[..., None], ((0, 0), (0, 0), (6, 0))),
        "adj": np.pad(data["adj"][:, None], ((0, 0), (6, 0))),
    }
    return values, dict(loss=0.15, examples=[dict(years=6)] * 5), extra, t


def test_leaf_training_evidence_rejects_missing_vjp_or_stale_rows():
    args = trial()
    record = args[1]
    record["leaf"] = fit.audit(*args, "leaf_pair")
    fit.check_leaf(record, "leaf_pair")
    for k in ("added", "objective_value"):
        changed = copy.deepcopy(record)
        changed["leaf"][k] += 0.1
        with pytest.raises(ValueError):
            fit.check_leaf(changed, "leaf_pair")
    args[2]["adj"][:] = 0
    with pytest.raises(ValueError):
        fit.audit(*args, "leaf_pair")


def test_tracking_adapter_preserves_original_carbon_outputs_and_gradient():
    stub = SimpleNamespace(factors=np.array([1.0, 0.0]), values=[])

    def kernel(operand, coeff):
        np.testing.assert_array_equal(coeff, [1.0, 0.0])
        return None, ((5.0, (operand, "audit")), ("gradient", "cotangent"))

    fn = fit.Source.tracked(stub, kernel)
    assert fn("obs") == (None, ((5.0, "obs"), ("gradient", "cotangent")))
    assert stub.values == ["audit"]


def test_compiled_five_arm_objective_matches_joint_plus_leaf(monkeypatch):
    """Run the actual B24b scalar objective and B10 split VJP API with a tiny mocked process."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from research.monthly_coarse_graining import daily_joint, projection_fit

    with jax.enable_x64(True):
        n = 365
        t = jnp.arange(21, dtype=jnp.float64) / 10
        site = SimpleNamespace(exchange=SimpleNamespace(parameters={"lai_light": SimpleNamespace(laitab=t)}))
        basis = jnp.arange(1, n + 1, dtype=jnp.float64) / n

        def point(p, i):
            return jnp.column_stack(
                [basis * (v + 1) + p[0] * (i + 1) for v in range(6)] + [0.7 + basis * p[1] * (i + 1)]
            )

        def rollout(p, norm, site, column, params, days, trace):
            x = point(p, params)
            carbon = SimpleNamespace(valid=jnp.ones(n, bool), balance=jnp.zeros(n))
            return None, (SimpleNamespace(obs=x[:, :6], carbon=carbon), None), x[:, 6], jnp.array(0.0)

        monkeypatch.setattr(obj, "unroll", rollout)
        monkeypatch.setattr(
            projection_fit,
            "original",
            lambda d, p, z, norm: (jnp.mean((d.obs - z.obs) ** 2), (jnp.zeros(15), jnp.zeros(8))),
        )
        y = [point(jnp.array([0.08, 0.04]), i) for i in range(5)]
        p = jnp.array([0.1, 0.03])
        weights = jnp.ones(2)
        targets = [daily_joint.Target(label, None, None, None) for label in y]

        def scalar(v, i, ref, adj):
            return obj.objective(v, None, site, None, i, None, targets[i], ref, y[0], adj, i == 0, weights, weights)

        zero = jnp.zeros_like(y[0])

        def whole(v):
            return sum(scalar(v, i, point(v, 0), zero)[0] for i in range(5)) / 5

        errors, g = checkify.checkify(jax.grad(whole))(p)
        errors.throw()
        split = checkify.checkify(jax.value_and_grad(scalar, argnums=(0, 2), has_aux=True))
        carry = zero
        grads = []
        values = []
        for i in [1, 2, 3, 4, 0]:
            err, ((_, (_, report)), (gi, cot)) = split(p, i, point(p, 0), carry if i == 0 else zero)
            err.throw()
            grads.append(gi)
            values.append(report[0])
            carry = carry + cot
        np.testing.assert_allclose(sum(grads) / 5, g, atol=1.0e-10, rtol=0)
        np.testing.assert_allclose(sum(values) / 5, whole(p), atol=1.0e-10, rtol=0)
        assert np.linalg.norm(carry[:, 6]) > 0
