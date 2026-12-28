"""D10 teacher adapter contract. Inspect an existing, permitted training trajectory without resimulation."""

import json
from time import perf_counter, process_time

import numpy as np

from . import forge_pool as spec
from . import forge_runtime as runtime
from .delivery_capture import verify

# These shapes refer to the original label block, before daily_fit.sample assembles model inputs.
SHAPES = {
    "conditional_dawn": dict.fromkeys(("lai", "veget", "vcmax", "temp_growth", "inundation"), ()),
    "exchange_in": dict.fromkeys(("humrel", "qsurf"), (48,)),
    "final_exit": dict.fromkeys(("next_humrel", "next_qsurf"), ()),
    "half_hour": dict(growth=(48,), shumdiag=(48, 11), stempdiag=(48, 11)),
    "day_end": dict(moisture=(11,), roots=(11,), obs=(6,)),
}
OBS = ("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")
SITE = "305.0-097.0"


def schema():
    return {
        name: dict(role=role, dtype="float64", shape=["days", *shape])
        for role, items in SHAPES.items()
        for name, shape in items.items()
    }


def validate_block(z, days, entering):
    """Validate a canonicalized chunk without imposing a storage format or using a future slice."""
    verify(type(days) is int and days > 0, "chunk length")
    for name, rule in schema().items():
        verify(name in z, "missing " + name)
        values = np.asarray(z[name])
        verify(
            values.shape == (days, *rule["shape"][1:]) and values.dtype == np.float64 and np.isfinite(values).all(),
            "invalid " + name,
        )
    last = {}
    for name in SHAPES["exchange_in"]:
        inlet, outlet = z[name], z["next_" + name]
        np.testing.assert_array_equal(inlet[0, 0], entering[name], err_msg=name + " first inlet")
        np.testing.assert_array_equal(inlet[1:, 0], outlet[:-1], err_msg=name + " daily handoff")
        last[name] = float(outlet[-1])
    return last


def run(a):
    from . import atlas_data, daily_fit, joint_common, multisoil_cache, multisoil_labels
    from . import teacher50_store as store

    start = perf_counter(), process_time()
    _, _, data, info = runtime.start(
        a, "forge_schema", "multisoil_labels", "multisoil_cache", "daily_fit", "joint_common"
    )
    verify(info["dataset"] == a.dataset and SITE in spec.pool(), "training sample")
    verify(set(schema()) == set(multisoil_cache.TARGETS), "provider target schema changed")
    import jax

    x = spec.read(a.root, SITE, data, full=True)
    folder = a.root / atlas_data.OUT / "sites" / SITE / "labels-01"
    r, pin = store.sealed(folder)
    verify(r["site"] == SITE and r["physics"] == spec.PHYSICS and r["stage"] == "labels", "wrong origin")
    c = x.case.column
    entering = dict(humrel=float(c.fast.humrel), qsurf=float(c.fast.qsurf))
    offset = 0
    chunks = []
    for year, h, z, state, _ in multisoil_labels.read(folder, r, x.params):
        n = len(z["obs"])
        verify(h["before"] == 48 * offset and h["after"] == 48 * (offset + n) == int(state.clock), "block clock")
        take = slice(offset, offset + n)
        days = jax.tree.map(lambda v: v[take], x.case.days)
        np.testing.assert_array_equal(z["clock"], days.end_clock)
        np.testing.assert_array_equal(z["obs"], np.column_stack([z["carbon." + key] for key in OBS]))
        np.testing.assert_array_equal(z["obs"], x.obs[take])
        entering = validate_block(z, n, entering)
        for key, value in entering.items():
            np.testing.assert_array_equal(value, getattr(state.fast, key))
        expected = x.sample._replace(
            **{k: jax.tree.map(lambda v: v[take], getattr(x.sample, k)) for k in x.sample._fields[1:]}
        )
        # This reconstructs only the label view. The initial vector is always from the cold origin.
        view = daily_fit.sample(x.case.site, c, days, z)
        fingerprint = joint_common.fingerprint(view)
        verify(fingerprint == joint_common.fingerprint(expected), "training view mismatch")
        chunks.append(
            dict(
                end=year,
                days=n,
                clock=int(state.clock),
                receipt=r["arms"]["base"][str(year)]["report"],
                view=fingerprint,
                additional_half_hour=[
                    k
                    for k in ("transpir", "gsmean", "active", "gpp", "wet", "bare", "temp_sol")
                    if k in z and z[k].shape == (n, 48)
                ],
            )
        )
        offset += n
        print(SITE, year, offset, flush=True)
    verify(offset == 18250 and chunks[-1]["clock"] == 876000, "shortened record")
    runtime.finish(info)
    out = a.root / spec.OUT / "schema"
    out.mkdir()
    report = dict(site=SITE, runtime=info, labels=pin, schema=schema(), obs=OBS, chunks=chunks, **store.elapsed(start))
    print(store.seal(out, report))


if __name__ == "__main__":
    p = runtime.parser(__doc__)
    p.add_argument("--dataset")
    p.add_argument("--describe", action="store_true")
    a = p.parse_args()
    if a.describe:
        print(json.dumps(dict(labels=schema(), obs=OBS), indent=2))
    else:
        verify(bool(a.dataset), "pinned data required")
        run(a)
