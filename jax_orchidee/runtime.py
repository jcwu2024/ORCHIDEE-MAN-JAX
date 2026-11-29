"""Runtime configuration helpers for local ORCHIDEE-JAX development scripts."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


def configure_jax_compilation_cache(root: str | Path) -> Path | None:
    """Enable JAX's persistent cache under ``ORCHIDEE_OUTPUT_ROOT``.

    The cache stores XLA compilation artifacts only. It does not alter model
    inputs, process ordering, or numerical kernels.
    """

    if os.environ.get("ORCHJAX_DISABLE_COMPILATION_CACHE", "").strip() in {"1", "true", "TRUE", "yes", "YES"}:
        return None

    from jax import config

    cache_dir = Path(
        os.environ.get("ORCHIDEE_OUTPUT_ROOT", Path(root) / "outputs")
    ).expanduser() / "xla_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    config.update("jax_compilation_cache_dir", str(cache_dir))
    config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
    config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    return cache_dir


_year_start_lowerings = ContextVar("_year_start_lowerings", default=None)


@contextmanager
def reuse_year_start_lowerings(lowerings):
    """Use the annual runner's bounded startup cache for the first day."""
    token = _year_start_lowerings.set(lowerings)
    try:
        yield
    finally:
        _year_start_lowerings.reset(token)


def current_year_start_lowerings():
    """Return the annual runner's startup compilation cache, if in scope."""
    return _year_start_lowerings.get()


def call_year_start_kernel(kernel, static_names, /, **kwargs):
    """Run an argument-only JIT, retaining one lowering per startup kernel.

    The usual JIT handles nested traces and calls outside the annual scope.
    The driver's global cache release frees the loaded startup programs before
    the much larger later-day block is prepared.
    """
    lowerings = current_year_start_lowerings()
    if lowerings is None:
        return kernel(**kwargs)

    import jax

    # The abstract types below identify the layout, not device placement.
    if jax.device_count() != 1 or jax.config.jax_disable_jit:
        return kernel(**kwargs)

    dynamic = {name: value for name, value in kwargs.items() if name not in static_names}
    leaves, layout = jax.tree_util.tree_flatten(dynamic)
    if any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
        return kernel(**kwargs)
    specialization = (
        tuple((name, type(kwargs[name]), kwargs[name]) for name in static_names if name in kwargs),
        layout, tuple(jax.typeof(leaf) for leaf in leaves),
        jax.config.jax_enable_x64, jax.config.jax_default_matmul_precision, jax.config.jax_default_device,
    )
    previous = lowerings.get(kernel)
    if previous is None or previous[0] != specialization:
        # Drop the superseded lowering before constructing another one.
        lowerings.pop(kernel, None)
        del previous
        lowered = kernel.lower(**kwargs)
        lowerings[kernel] = (specialization, lowered)
    else:
        lowered = previous[1]
    # An empty option set preserves the default compiler options. JAX 0.10.1
    # only attaches a loaded executable to Lowered when options are omitted.
    return lowered.compile(compiler_options={})(**dynamic)
