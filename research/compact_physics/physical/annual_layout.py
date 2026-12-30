"""Recover a native executable-year packet from an authenticated leaf stream.

The cold-year tree has a different field order. The layout manifest contains
only field names, shape, array dtype and container type, no physical values.
Every numeric byte, including the local timestep and three source cursors,
comes from the requested site's own independent trajectory. Clock bindings
are freshly admitted from the actual forcing metadata and predecessor cursor.
"""

import io
import sys
from pathlib import Path

import numpy as np

from jax_orchidee.driver import orchestration as driver
from jax_orchidee.driver.source_clock import SourceClockRuntime, source_clock_setup_from_config
from jax_orchidee.stomate.soilcarbon_kernels import AltCalcDocResult
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import native_capture
from ..renewal import records
from ..winter import chain

SCHEMA_SAMPLE = "90fb576e4d417f9addc82685fdfdd1597f0c88085ccfb200e6104e29f70531bf"
SCHEMA_KEY = "36fb40a34f832df1226a152d70988d745736494febaf90329bf5a16f74c3405b"
LEAVES = 373


def describe(packet):
    def desc(v):
        if isinstance(v, dict):
            return ["dict", [[key, desc(v[key])] for key in sorted(v)]]
        if isinstance(v, AltCalcDocResult):
            return ["alt", [desc(a) for a in v]]
        a = np.asarray(v)
        verify(a.dtype.kind in "iubf", "unexpected type")
        return ["array", a.dtype.str, a.shape]

    return [
        [component, [[name, desc(value)] for name, value in fields.items()]]
        for component, fields in packet.fields_by_component.items()
    ]


def export(path, output):
    from . import host_packets

    packet = host_packets.read(path, SCHEMA_SAMPLE)
    verify(chain.packet_key(packet, 1962, 365) == SCHEMA_KEY, "layout witness")
    return records.write(output, records.encode(dict(leaf_count=LEAVES, format=describe(packet))))


def cursor(raw):
    verify(raw.dtype == np.uint8 and raw.shape == (8,), "clock byte layout")
    return np.frombuffer(raw.tobytes(), dtype="<i8").reshape(())


def runtime(fields, year, setup):
    start = (year - 1961) * 17520
    state = SourceClockRuntime(setup.binding, *(cursor(fields[f"leaf{i}"]) for i in range(370, 373)))
    verify(
        setup.forcing_year == year
        and setup.binding.calendar == "noleap"
        and setup.binding.date0 == 715765
        and setup.binding.dt == 1800
        and setup.binding.initialization_istp == start
        and int(state.last_applied_istp) == start + 17520
        and int(state.anchor_local_tstep) == 0
        and int(state.anchor_source_istp) == start + 1
        and int(cursor(fields["leaf0"])) == 17519,
        "native clock",
    )
    return state


def unpack_fields(spec, fields, year):
    """Decode a post-cold numerical leaf stream. Caller must verify the producer digest."""
    verify(
        set(fields) == {f"leaf{i}" for i in range(LEAVES)} and spec["leaf_count"] == LEAVES and year >= 1962,
        "annual structure",
    )
    count = 1

    def value(d):
        nonlocal count
        if d[0] == "dict":
            return {k: value(v) for k, v in d[1]}
        if d[0] == "alt":
            return AltCalcDocResult(*(value(a) for a in d[1]))
        verify(d[0] == "array" and np.dtype(d[1]).kind in "iubf", "unknown descriptor")
        raw = fields[f"leaf{count}"]
        count += 1
        verify(raw.dtype == np.uint8 and raw.ndim == 1, "leaf bytes")
        return np.frombuffer(raw.tobytes(), dtype=d[1]).reshape(tuple(d[2]))

    groups = {group: {k: value(desc) for k, desc in items} for group, items in spec["format"]}
    verify(count == 370, "layout incomplete")
    return groups


def recover(spec, fields, clock, year, expected):
    groups = unpack_fields(spec, fields, year)
    state = driver.fast_state_from_previous_fields(
        tstep=cursor(fields["leaf0"]),
        fields_by_component=groups,
        provenance_by_component=driver._previous_step_state_provenance(),
        source_clock_runtime=clock,
    )
    for k, x in native_capture.freeze(state).items():
        np.testing.assert_array_equal(x, fields[k])
    packet = driver.previous_packet_from_fast_state(state)
    verify(chain.packet_key(packet, year, 365) == expected, "different field mapping or numeric packet")
    return state


def restore(spec, base, rows, ctx, year):
    setup = driver._source_clock_setup(ctx)
    for y in range(1961, year + 1):
        path = base / f"y-{y}.npz"
        verify(path.resolve(strict=True) == path and path.stat().st_size < 2**21, "path")
        data = path.read_bytes()
        verify(sha(data) == rows[y - 1961]["file"], "changed journal object")
        with np.load(io.BytesIO(data), allow_pickle=False) as d:
            keys = (
                ("leaf0", "leaf370", "leaf371", "leaf372") if y < year else [k for k in d.files if k.startswith("leaf")]
            )
            fields = {key: d[key] for key in keys}
        current = runtime(fields, y, setup)
        if y == year:
            return recover(spec, fields, current, y, rows[y - 1961]["final"])
        setup = source_clock_setup_from_config(
            ctx.config_path,
            run_def_path=ctx.run_def_path,
            run_def_values=ctx.run_def_values,
            first_step_bundle=ctx.first_step_bundle,
            reference_run_dir=ctx.reference_run_dir,
            forcing_year=y + 1,
            previous_runtime=current,
            restart_from_memory=True,
        )
    raise ValueError("no restored year")


if __name__ == "__main__":
    print(export(*(Path(p).resolve() for p in sys.argv[1:])))
