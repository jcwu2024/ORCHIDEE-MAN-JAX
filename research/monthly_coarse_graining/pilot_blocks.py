"""Host-side temporal blocking with exact cross-block reverse propagation."""

import jax
import jax.numpy as jnp

from .carbon_pilot import day, simulate


def terminal_loss(metrics):
    return 0.5 * jnp.sum((metrics[-1, :2] / 10.0) ** 2)


def blocked(initial, params, months, size, *, daily_step=day):
    """Compile once per shape. Recompute local trajectories in reverse order.

    The terminal loss acts only in the last block. Every preceding block
    receives the next block's full 21-component state cotangent.
    """
    batched = initial.ndim == 2
    axis = int(batched)
    count = months.shape[axis]
    if not 0 < size <= count or count % size:
        raise ValueError("block size must divide duration")

    def trajectory(s, p, x):
        return simulate(s, p, x, daily_step=daily_step)

    def objective(s, p, x, seed, last):
        states, outputs = trajectory(s, p, x)
        return jnp.vdot(seed, states[-1]) + last * terminal_loss(outputs)

    forward = jax.vmap(trajectory) if batched else trajectory
    backward = jax.grad(objective, argnums=(0, 1, 2))
    if batched:
        backward = jax.vmap(backward, in_axes=(0, 0, 0, 0, None))

    chunks = jnp.split(months, count // size, axis=axis)
    fwd = jax.jit(forward).lower(initial, params, chunks[0]).compile()
    bwd = jax.jit(backward).lower(initial, params, chunks[0], initial, jnp.asarray(1.0)).compile()

    def execute():
        starts, states, outputs = [], [], []
        current = initial
        for x in chunks:
            starts.append(current)
            ends, y = fwd(current, params, x)
            states.append(ends)
            outputs.append(y)
            current = ends[..., -1, :]
        seed = jnp.zeros_like(initial)
        total = jnp.zeros_like(params)
        dx = []
        for i in reversed(range(len(chunks))):
            seed, part, grad = bwd(starts[i], params, chunks[i], seed, jnp.asarray(float(i == len(chunks) - 1)))
            total = total + part
            dx.append(grad)
        traj = jnp.concatenate(states, axis=axis), jnp.concatenate(outputs, axis=axis)
        value = (jax.vmap(terminal_loss) if batched else terminal_loss)(traj[1])
        return (value, traj), (seed, total, jnp.concatenate(dx[::-1], axis=axis))

    return execute, max(k.memory_analysis().temp_size_in_bytes for k in (fwd, bwd))
