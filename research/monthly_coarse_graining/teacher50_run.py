"""D2. One physical trajectory at a time, resumable on exact 5-year boundaries.

The only carry into a resumed scan is the previous verified, same-arm column.
No previous experiment supplies a state. Keep attempts separate from data.
"""

import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_origin_teacher as origin
from . import compact_package as pkg
from . import compact_run, daily_labels
from . import teacher50_source as source
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = (*source.SOURCES, "teacher50_run")


def binding(site, arm, inputs, params):
    store.scope(site, arm)
    verify(arm in store.ARMS, "unknown arm")
    scales = list(daily_labels.ARMS[arm])
    verify(np.asarray(params).shape == (4,) and np.isfinite(params).all(), "four finite parameters")
    return dict(
        site=site,
        arm=arm,
        inputs=inputs,
        contract=store.contract(),
        code=sha(json.dumps(scripts(SOURCES), sort_keys=True).encode()),
        axes=list(compact_run.PARAMS),
        scales=scales,
        params=(np.asarray(params) * scales).tolist(),
    )


def header(link, end, previous):
    verify(end in store.ENDS, "block boundary")
    return dict(
        link=link, first=end - 4, last=end, before=(end - 1965) * 17520, after=(end - 1960) * 17520, previous=previous
    )


def prefix(folder):
    """An incomplete staging directory is never a committed block."""
    if not folder.exists():
        return ()
    found = {child.name for child in folder.iterdir()}
    ends = store.ENDS[: len(found)]
    verify(found == set(map(str, ends)), "missing or unexpected block")
    return ends


def read_column(folder, key, digest, clock):
    fields = pkg.read_npz(folder / f"{key}.npz", digest)
    start = pkg.rebuild(fields)
    verify(set(start) == {"column"} and len(fields) == 45 and int(start["column"].clock) == clock, "column checkpoint")
    return start["column"]


def read_block(folder, header, *, expected=None):
    info, digest = store.sealed(folder, expected)
    verify(info["header"] == header, "broken trajectory chain")
    part = pkg.read_npz(folder / "labels.npz", info["labels"])
    verify(len(part) == 54 and all(len(a) == store.DAYS for a in part.values()), "block coverage")
    np.testing.assert_array_equal(part["clock"], header["before"] + 48 * np.arange(1, store.DAYS + 1))
    state = read_column(folder, "end", info["state"], header["after"])
    first = header["before"] == 0
    verify(first == ("day1" in info) == ("control" in info), "first-day evidence")
    one = read_column(folder, "day1", info["day1"], 48) if first else None
    return digest, part, state, one


def check_block(fields, start, state, day1, seed, meta):
    from . import bridge_origin_labels as labels

    verify(int(start.clock) == meta["before"] and int(state.clock) == meta["after"], "state time")
    clock = meta["before"] + 48 * np.arange(1, store.DAYS + 1)
    verify(len(fields) == 54, "daily and subdaily labels")
    for key in labels.DAWN:
        np.testing.assert_array_equal(fields[key][0], getattr(start.plant, key), err_msg=key)
    soil = state.fast.soil
    endpoints = dict(
        carbon=state.plant.carbon,
        roots=soil.soil.roots,
        moisture=soil.soil.mc,
        temperature=state.fast.thermal.ptn[0, :, 1],
        store=soil.store,
        us=soil.soil.us,
        next_humrel=state.fast.humrel,
        next_qsurf=state.fast.qsurf,
        inundation=state.inundation,
    )
    for key, value in endpoints.items():
        np.testing.assert_array_equal(fields[key][-1], value, err_msg=key)
    if meta["before"] == 0:
        verify(day1 is not None, "missing establishment")
        checks = labels.audit(fields, clock, start, day1, state, seed)
    else:
        verify(day1 is None, "repeated establishment")
        daily_labels.validate(fields, clock, start)
        checks = compact_run.audit(fields, start, state, 0, meta["first"])
    verify(checks["last_clock"] == meta["after"], "audited clock")
    return {k: checks[k] for k in ("closure", "min_soil_K", "last_clock")}


class Kernels:
    def __init__(self, report):
        self.report = report
        self.compiled = {}
        report.update(builds={}, calls=[])

    def __call__(self, key, fn, args):
        if key not in self.compiled:
            self.compiled[key], self.report["builds"][key] = compact_run.compile_checked(fn, *args)
        value, timing = compact_run.execute(self.compiled[key], *args)
        self.report["calls"].append(dict(kernel=key, clock=int(value[0].clock), **timing))
        return value


def compute(init, days, previous, meta, invoke, status):
    import jax

    from . import bridge_cold_model, bridge_origin_labels

    site, seed = init["site"], init["seed"]
    params = np.asarray(meta["link"]["params"])
    state, one, pairs, control = previous, None, [], None
    if meta["before"] == 0:
        args = (site, state, params, seed, jax.tree.map(lambda a: a[0], days))
        ref, daily, _ = invoke("reference", bridge_cold_model.physical_first, args)
        state, pair = invoke("first", bridge_origin_labels.first, args)
        control = origin.compare(
            pkg.flatten(dict(state=state, daily=pair[0])), pkg.flatten(dict(state=ref, daily=daily))
        )
        one = jax.device_get(state)
        pairs.append(jax.tree.map(lambda a: np.asarray(a)[None], pair))
    for year in range(meta["first"], meta["last"] + 1):
        status["year"] = year
        stop = (year - 1960) * 365
        begin = max(stop - 365, 1)
        verify(int(state.clock) == begin * 48, "incoming year cursor")
        part = jax.tree.map(lambda a: a[begin:stop], days)
        state, pair = invoke(str(stop - begin), daily_labels.simulate, (site, state, params, part))
        verify(int(state.clock) == stop * 48, "outgoing year cursor")
        pairs.append(jax.device_get(pair))
    daily, labels = jax.tree.map(lambda *arrays: np.concatenate(arrays), *pairs)
    fields = pkg.flatten(daily)
    verify(len(fields) == 33 and len(labels) == 21 and not (fields.keys() & labels.keys()), "label schema")
    fields.update(labels)
    return fields, jax.device_get(state), one, control


def publish(folder, destination, meta, fields, state, one, control, checks, timing):
    """Atomically expose a fully read-back block, leaving interrupted attempts alone."""
    verify(not destination.exists() and destination.name == str(meta["last"]), "refuse to replace block")
    folder.mkdir()
    info = dict(header=meta, checks=checks, compute=timing)
    info["labels"] = store.saved(folder / "labels.npz", fields)
    info["state"] = store.saved(folder / "end.npz", pkg.flatten(dict(column=state)))
    if one is not None:
        info.update(day1=store.saved(folder / "day1.npz", pkg.flatten(dict(column=one))), control=control)
    digest = store.seal(folder, info)
    destination.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(destination)
    return digest


def run(args, report):
    import jax

    site = args.site
    verify(not args.pause or site == store.SITES[0], "only the preregistered 021 pause")
    verify(not args.pause or not args.resume, "conflicting modes")
    verify(args.archive.resolve().parent == args.output.resolve().parent, "attempt and archive must be siblings")
    if args.resume:
        verify(args.archive.is_dir(), "missing archive to resume")
    else:
        args.archive.mkdir(exist_ok=False)
    verify({p.name for p in args.archive.iterdir()} <= set(store.ARMS), "unknown arm in archive")
    start, days, _, inputs = source.load(args.inputs, site)
    report.update(inputs=inputs, arms={}, paused=args.pause, resumed=args.resume)
    invoke = Kernels(report)
    initial, met = jax.block_until_ready(jax.device_put((start, days)))
    gap = False
    for arm in store.ARMS:
        folder = args.archive / arm
        existing = prefix(folder)
        verify(not (gap and existing), "unexpected later arm beyond missing blocks")
        link = binding(site, arm, inputs, start["params"])
        previous, state = inputs, start["column"]
        records = report["arms"][arm] = {}
        for end in store.ENDS:
            before = perf_counter(), process_time()
            active = report["active"] = dict(arm=arm, end=end, year=end - 4)
            meta = header(link, end, previous)
            path = folder / str(end)
            if end in existing:
                digest, fields, new, one = read_block(path, meta)
                check_block(fields, state, new, one, start["seed"], meta)
                action = "verified"
            else:
                gap = True
                fields, new, one, control = compute(initial, met, jax.device_put(state), meta, invoke, active)
                timing = store.elapsed(before)
                checks = check_block(fields, state, new, one, start["seed"], meta)
                digest = publish(
                    args.output / f"{arm}-{end}.pending", path, meta, fields, new, one, control, checks, timing
                )
                action = "published"
            state, previous = new, digest
            records[str(end)] = dict(action=action, report=digest, **store.elapsed(before))
            print(site, arm, action, end, int(state.clock), flush=True)
            del report["active"], fields
            if args.pause and end == 1970:
                return
    verify(not args.pause and gap, "no new blocks produced")


if __name__ == "__main__":
    parser = store.new_parser(__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--pause", action="store_true", help="stop after 021 base 1970")
    parser.add_argument("--resume", action="store_true")
    store.job(parser.parse_args(), "generate", SOURCES, run)
