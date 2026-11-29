"""Runtime configuration helpers for local ORCHIDEE-JAX development scripts."""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path


def process_mapping_count() -> int | None:
    """Read the current Linux process's live virtual memory areas."""
    try:
        with Path("/proc/self/maps").open("rb") as mappings:
            return sum(1 for _ in mappings)
    except OSError:
        return None


@dataclass
class AnnualLoadedBlock:
    """Opt-in CPU executable retention under the process mapping budget."""

    map_limit: int
    year: int | None = None
    startup_start_maps: int | None = None
    observed_startup_growth: int = 0
    enabled: bool = True
    lowering: object | None = None
    executable: object | None = None
    startup_scan: tuple[object, object] | None = None

    @classmethod
    def on_single_linux_cpu(cls):
        if sys.platform != "linux":
            return None
        try:
            if len(os.sched_getaffinity(0)) != 1:
                return None
            limit = int(Path("/proc/sys/vm/max_map_count").read_text(encoding="ascii"))
        except (OSError, ValueError):
            return None
        return cls(limit)

    def _reserve(self) -> int:
        # Allow for transient work between sampled startup boundaries.
        return max(4096, self.observed_startup_growth // 4)

    def _has_headroom(self, current: int | None, extra: int = 0) -> bool:
        return current is not None and current + extra + self._reserve() < self.map_limit

    def _maps_after_startup_eviction(self, reason: str, extra: int = 0) -> int | None:
        current = process_mapping_count()
        if self.startup_scan is not None and not self._has_headroom(current, extra):
            self.clear_startup_scan(reason)
            current = process_mapping_count()
        return current

    def begin_year(self, year: int) -> None:
        self.year = year
        if not self.enabled:
            return
        current = self._maps_after_startup_eviction("startup_map_budget", self.observed_startup_growth)
        if current is None or (
            self.executable is not None
            and not self._has_headroom(current, self.observed_startup_growth)
        ):
            self.disable("startup_map_budget")
        self.startup_start_maps = current

    def check_live_headroom(self) -> None:
        if self.executable is not None:
            current = self._maps_after_startup_eviction("live_map_budget")
            if not self._has_headroom(current):
                self.disable("live_map_budget")

    def observe_startup(self) -> None:
        if not self.enabled:
            return
        current = process_mapping_count()
        if current is None or self.startup_start_maps is None:
            self.disable("startup_maps_unavailable")
            return
        self.observed_startup_growth = max(self.observed_startup_growth, current - self.startup_start_maps)
        self.check_live_headroom()

    def record(self, action: str, **details) -> None:
        print(json.dumps({
            "event": "loaded_later_day_block", "action": action, "year": self.year,
            "pid": os.getpid(), "maps": process_mapping_count(), "map_limit": self.map_limit, **details,
        }), file=sys.stderr, flush=True)

    def select(self, lowering):
        if self.lowering is lowering and self.executable is not None:
            self.record("reuse", executable_id=id(self.executable))
            return self.executable
        self.clear("incompatible_lowering")
        executable = lowering.compile(compiler_options={})
        if self.enabled and self.observed_startup_growth > 0:
            current = process_mapping_count()
            if current is None or current + self.observed_startup_growth + self._reserve() >= self.map_limit:
                self.disable("retention_map_budget")
            else:
                self.lowering, self.executable = lowering, executable
        self.record("load", executable_id=id(executable), retained=self.executable is not None)
        return executable

    def select_startup_scan(self, lowering):
        cached = self.startup_scan
        if cached is not None and cached[0] is lowering:
            self.record("startup_scan_reuse", executable_id=id(cached[1]))
            return cached[1]
        self.clear_startup_scan("incompatible_lowering")
        del cached
        executable = lowering.compile(compiler_options={})
        # Keep the extra mapping once the seven-day program has been admitted.
        # A new seven-day compile releases the startup slot.
        if self.executable is not None and self._has_headroom(process_mapping_count()):
            self.startup_scan = (lowering, executable)
        if self.enabled:
            self.record("startup_scan_load", executable_id=id(executable), retained=self.startup_scan is not None)
        return executable

    def clear_startup_scan(self, reason: str) -> None:
        if self.startup_scan is not None:
            self.startup_scan = None
            self.record("startup_scan_release", reason=reason)

    def disable(self, reason: str) -> None:
        self.enabled = False
        self.clear(reason)
        self.record("fallback", reason=reason)

    def clear(self, reason: str) -> None:
        self.clear_startup_scan(reason)
        if self.executable is not None:
            self.lowering = self.executable = None
            self.record("release", reason=reason)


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


def read_year_start_input(reader, /, *args, files, selection=(), **kwargs):
    """Reuse an unchanged input projection within the same annual runner."""
    annual = current_year_start_lowerings()
    if annual is None or not files:
        return reader(*args, **kwargs)

    versions = []
    for file in files:
        path = Path(file).resolve()
        try:
            stat = path.stat()
            version = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        except FileNotFoundError:
            version = None
        versions.append((path, version))
    identity = (selection, tuple(versions))
    cached = annual.get(reader)
    if cached is not None and cached[0] == identity:
        return cached[1]
    result = reader(*args, **kwargs)
    annual[reader] = (identity, result)
    return result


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
    retained = lowerings.get(AnnualLoadedBlock)
    if retained is not None:
        retained.check_live_headroom()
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
