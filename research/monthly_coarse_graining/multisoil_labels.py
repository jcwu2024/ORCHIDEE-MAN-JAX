"""D5 physical teacher, independent of the native and uninstrumented runs.

A previously published, hash-checked five-year prefix may be imported only
from the same site's own earlier attempt. A new attempt never edits that tree.
A prefix is not a release of the trajectory.
"""

import json
import re
import shutil
from time import perf_counter, process_time

import numpy as np

from . import compact_run
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_physical as physical
from . import teacher50_run as blocks
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = tuple(dict.fromkeys((*physical.SOURCES, "multisoil_labels", "bridge_origin_labels", "daily_labels")))
AXES = ("vcmax25", "maint_resp_slope_c", "alloc_min", "residence_time")
ARMS = {"base": (1.0,) * 4}
for i, (name, delta) in enumerate(zip(AXES, (0.10, 0.15, 0.10, 0.10), strict=True)):
    for direction, sign in (("plus", 1), ("minus", -1)):
        ARMS[name + "_" + direction] = tuple(round(1.0 + sign * delta, 2) if j == i else 1.0 for j in range(4))


def binding(site, arm, digest, params, code):
    cls = common.scope(site)
    verify(arm in ARMS and tuple(s.lower() for s in compact_run.PARAMS) == AXES, "arm")
    verify(np.shape(params) == (4,) and np.isfinite(params).all(), "base parameter vector")
    scales = list(ARMS[arm])
    return dict(
        site=site,
        njsc=cls,
        arm=arm,
        inputs=digest,
        axes=list(compact_run.PARAMS),
        scales=scales,
        params=(np.asarray(params) * scales).tolist(),
        arjv="fixed_at_base",
        contract=dict(protocol=common.PLAN, physics=common.native.PHYSICS, package=store.PACKAGE),
        code=sha(json.dumps(code, sort_keys=True).encode()),
    )


def read(folder, record, params, arm="base", through=2010):
    """Stream a strictly delimited prefix and check the station, forcing, arm, and source chain."""
    verify(through in store.ENDS, "end of five-year block")
    link = binding(record["site"], arm, record["inputs"], params, record["source"])
    entries = record["arms"][arm]
    verify(set(entries) == set(map(str, store.ENDS)), "complete arm required")
    previous = record["inputs"]
    for end in store.ENDS:
        meta = blocks.header(link, end, previous)
        previous, fields, state, first = blocks.read_block(
            folder / arm / str(end), meta, expected=entries[str(end)]["report"]
        )
        yield end, meta, fields, state, first
        if end == through:
            break


def run(args, report):
    import jax

    verify(len(set(args.arms)) == len(args.arms), "duplicate arm")
    parent = args.output.parent
    previous_attempt = None
    if args.resume:
        verify(re.fullmatch("labels-[0-9]+", args.resume) and args.resume != args.output.name, "different attempt")
        previous_attempt = parent / args.resume
        verify(previous_attempt.is_dir() and not previous_attempt.is_symlink(), "attempt folder")
        verify(not (previous_attempt / "complete.json").exists(), "use finished result directly")
    folder = parent / args.inputs
    start, days, _, digest = inputs.load(folder, args.site)
    report.update(
        inputs=digest, arms={}, resumed_from=args.resume, **physical.check_origin(args.root, args.site, folder, digest)
    )
    invoke = physical.Kernels(report)
    init, met = jax.block_until_ready(jax.device_put((start, days)))
    for arm in args.arms:
        output = args.output / arm
        existing = blocks.prefix(previous_attempt / arm) if previous_attempt else ()
        link = binding(args.site, arm, digest, start["params"], scripts(SOURCES))
        previous, state = digest, start["column"]
        results = report["arms"][arm] = {}
        for end in store.ENDS:
            before = perf_counter(), process_time()
            status = report["active"] = dict(arm=arm, end=end, year=end - 4)
            meta = blocks.header(link, end, previous)
            path = output / str(end)
            pending = args.output / f"{arm}-{end}.pending"
            if end in existing:
                source = previous_attempt / arm / str(end)
                pin, fields, new, one = blocks.read_block(source, meta)
                checks = blocks.check_block(fields, state, new, one, start["seed"], meta)
                allowed = {"end.npz", "labels.npz", "run.json", "complete.json"}
                if one is not None:
                    allowed.add("day1.npz")
                verify(
                    {p.name for p in source.iterdir()} == allowed
                    and all(not p.is_symlink() and p.is_file() for p in source.iterdir()),
                    "unexpected files",
                )
                shutil.copytree(source, pending)
                blocks.read_block(pending, meta, expected=pin)
                output.mkdir(exist_ok=True)
                pending.rename(path)
                action = "verified_copy"
            else:
                fields, new, one, control = blocks.compute(init, met, jax.device_put(state), meta, invoke, status)
                timing = store.elapsed(before)
                checks = blocks.check_block(fields, state, new, one, start["seed"], meta)
                pin = blocks.publish(pending, path, meta, fields, new, one, control, checks, timing)
                action = "published"
            state, previous = new, pin
            results[str(end)] = dict(action=action, report=pin, checks=checks, **store.elapsed(before))
            print(args.site, arm, action, end, int(state.clock), flush=True)
            del report["active"], fields
        verify(int(state.clock) == 876000, "complete 1961-2010 arm")


if __name__ == "__main__":
    parser = common.parser(__doc__)
    parser.add_argument("--inputs", default="input-01", choices=["input-01", "input-02"])
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=["base"])
    parser.add_argument("--resume", help="previous sibling attempt with completed blocks, e.g. labels-01")
    common.job(parser.parse_args(), "labels", SOURCES, run)
