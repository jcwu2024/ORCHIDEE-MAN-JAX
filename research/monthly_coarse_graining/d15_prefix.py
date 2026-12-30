"""D15 isolated candidate. Ordered root selection by 48-bit prefixes, not time batching."""

from contextlib import contextmanager


def support(xp, entering, wet):
    """Support BEFORE every half-hour. The wet mask already excludes top-layer stress.

    A layer survives a step if it wins or ties for the largest bit on the
    remaining layers. If nobody is wet all tie at zero. By induction, the
    survivors are precisely the initially live layers with the largest prefix.
    Each maximum full string has this same maximum prefix at every step.
    """
    if entering.shape != (11,) or wet.shape != (48, 11):
        raise ValueError("D15 requires one day of eleven-layer profiles")
    bit = xp.arange(47, -1, -1, dtype=xp.int64)
    labels = xp.sum(wet.astype(xp.int64) << bit[:, None], axis=0)
    live = entering != 0
    winner = xp.max(xp.where(live, labels, -1))
    return live[None, :] & (((labels ^ winner)[None, :] >> (bit[:, None] + 1)) == 0)


def uptake(entering, wet, amount):
    """Same gate, normalization, water and dry carry as rooted_boundary.uptake.

    hydrol.f90 hydrol_soil 6584–6629, 6641–6673 via root_replay._step.
    The only recurrent discrete decision is encoded by support(). The
    continuous values use the last valid scatter-free prefix index.
    """
    import jax
    import jax.numpy as jnp

    from research.monthly_coarse_graining.root_replay import PCENT

    profile = jnp.where(wet > 0, amount, 0.0)
    stress = jnp.clip(profile / PCENT, 0.0, 1.0).at[:, 0].set(0.0)
    live = support(jnp, entering, stress > 0)
    candidate = jnp.where(live, stress, 0.0)
    total = candidate.sum(-1)
    valid = total > 0.0
    weights = candidate / jnp.where(valid, total, 1.0)[:, None]
    last = jax.lax.cummax(jnp.where(valid, jnp.arange(1, 49, dtype=jnp.int32), 0))
    after = jnp.concatenate((entering[None], weights), axis=0)[last]
    h = jnp.sum(after * stress, axis=-1)
    growth = jnp.sum(after * profile, axis=-1)
    gate = jnp.max(jnp.where(live, wet, -jnp.inf), axis=-1)
    # Fail the existing geometry gate if finite-precision underflow invalidates
    # the prefix identity. Never grant a layer that rounded to zero a new root.
    ok = jnp.all((candidate == 0.0) | (weights > 0.0)) & jnp.all(jnp.isfinite(profile))
    return jnp.where(ok, after[-1], jnp.nan), h, growth, gate, profile


@contextmanager
def lowering(use_prefix):
    """Only while tracing a fresh single-process test executable. No source edits."""
    from research.monthly_coarse_graining import rooted_boundary as root

    original = root.uptake
    if use_prefix:
        root.uptake = uptake
    try:
        yield
    finally:
        root.uptake = original


def exercise():
    """Run only on remote test nodes. Include every dry carry in the differentiated objective."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from research.monthly_coarse_graining import forge_bench, rooted_boundary
    from research.monthly_coarse_graining.delivery_capture import verify

    rng = np.random.default_rng(101)
    n = 12
    roots = rng.random((n, 11))
    roots[:, 0] = 0
    roots[:3, 6:] = 0
    roots /= roots.sum(-1)[:, None]
    logits = rng.normal(size=(n, 48, 11))
    logits[0] = -1  # all dry
    logits[1, :, :6] = -1  # wet layers with no roots
    logits[2, :47] = 1  # long ties
    logits[3, 2:44] = -1
    logits[4] = 0
    logits[5, :, 2] = 1
    amounts = rng.uniform(0.02, 0.99, size=logits.shape)
    amounts[6, 1::2] = 0
    amounts[7, ::3] = 0.8
    cot = tuple(jnp.asarray(rng.normal(size=s)) for s in ((11,), (48,), (48,), (48,), (48, 11)))

    def both(f):
        def scalar(entering, wet, amount):
            out = f(entering, wet, amount)
            return sum(jnp.vdot(a, b) for a, b in zip(out, cot, strict=True)), out

        check = jax.jit(jax.vmap(jax.value_and_grad(scalar, (0, 1, 2), has_aux=True)))
        (_, out), grad = check(roots, logits, amounts)
        return forge_bench.snapshot(dict(primal=out, alive=out[0] != 0, derivative=grad))

    old, new = both(rooted_boundary.uptake), both(uptake)
    for data in (old, new):
        np.testing.assert_array_equal(data["primal_0"][:2], roots[:2])
    diff = forge_bench.compare(old, new)
    verify(diff["pass_1e8"] and diff["max_abs"]["alive"] == 0, "root primal or derivative")
    return dict(cases=n, dry=True, **diff)
