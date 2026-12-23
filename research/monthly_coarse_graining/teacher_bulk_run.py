"""D3. Produce complete 50-year labels. Continue only an authenticated same-arm prefix."""

import json
from time import perf_counter, process_time

import numpy as np

from . import daily_labels, teacher50_parameters
from . import teacher50_run as kernel
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_controls as controls
from . import teacher_bulk_design as design
from . import teacher_bulk_inputs as source
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = tuple(dict.fromkeys((*controls.SOURCES, *kernel.SOURCES, "teacher_bulk_design", "teacher_bulk_run")))


def arms(site, group):
    bulk.scope(site, new=group == "base")
    if group == "base":
        return bulk.BASE
    verify(
        group == "extra" and site in design.selected_sites() and bulk.EXTRA == design.EXTRA_ARMS,
        "outside the additional training design",
    )
    return tuple(bulk.EXTRA)


def binding(site, group, arm, inputs, params):
    verify(arm in arms(site, group), "unregistered training arm")
    scale = (daily_labels.ARMS if group == "base" else bulk.EXTRA)[arm]
    raw = np.asarray(params)
    verify(raw.shape == (4,) and np.isfinite(raw).all(), "four finite physical parameters")
    values = raw * np.asarray(scale)
    vc, c, alloc, residence = values
    # PFT14 source configuration, PARAMETER_MAP.md section 1 and native_carbon_inputs.
    verify(vc > 0 and c >= 0 and 0 <= alloc <= 0.8 and residence > 0, "physical parameter domain")
    outside = [
        key
        for key, old, x, (lo, hi) in zip(bulk.AXES, raw, values, teacher50_parameters.BOUNDS[:4], strict=True)
        if old != x and not lo <= x <= hi
    ]
    return dict(
        site=site,
        group=group,
        arm=arm,
        inputs=inputs,
        contract=bulk.contract(),
        design=design.TABLE_SHA256,
        code=sha(json.dumps(scripts(SOURCES), sort_keys=True).encode()),
        axes=list(bulk.AXES),
        scales=list(scale),
        params=values.tolist(),
        outside_calibration=outside,
    )


def archive(root, site, group):
    arms(site, group)
    return bulk.station(root, site) / f"{group}-blocks"


def base_proof(root, site, inputs):
    if site in store.SITES:
        folder = root / bulk.D2 / site / "accept01"
        r, pin = store.sealed(folder, bulk.pilot()["sites"][site]["accept"])
    else:
        r, pin = store.sealed(source.successful(root, site, "accept"))
        verify(r["contract"] == bulk.contract() and r["design"] == design.TABLE_SHA256, "base contract")
    verify(
        r["site"] == site
        and r["stage"] == "accept"
        and r["inputs"] == inputs
        and tuple(r["arms"]) == bulk.BASE
        and r["arms"]["base"]["daily"]["zero_mismatches"] == 0,
        "unaccepted base configuration",
    )
    return pin


def run(args, report):
    import jax

    site, group = args.site, args.stage
    requested = arms(site, group)
    start, days, _, inputs = source.load(source.inputs(args.root, site), site)
    _, physical = controls.read(args.root, site, inputs)
    report.update(
        inputs=inputs,
        physical=physical,
        arms={},
        design=design.TABLE_SHA256,
        arjv=float(start["site"].arjv),
        resumed=args.resume,
    )
    if group == "extra":
        report["base_accept"] = base_proof(args.root, site, inputs)
    directory = archive(args.root, site, group)
    if args.resume:
        verify(directory.is_dir(), "no prior archive")
    else:
        directory.mkdir(exist_ok=False)
    verify({p.name for p in directory.iterdir()} <= set(requested), "unexpected archive member")
    invoke = kernel.Kernels(report)
    initial, met = jax.block_until_ready(jax.device_put((start, days)))
    gap = False
    for arm in requested:
        folder = directory / arm
        existing = kernel.prefix(folder)
        verify(not (gap and existing), "unexpected arm after missing prefix")
        link = binding(site, group, arm, inputs, start["params"])
        previous, state = inputs, start["column"]
        records = report["arms"][arm] = {}
        for end in store.ENDS:
            before = perf_counter(), process_time()
            active = report["active"] = dict(arm=arm, end=end, year=end - 4)
            meta = kernel.header(link, end, previous)
            path = folder / str(end)
            if end in existing:
                digest, fields, new, one = kernel.read_block(path, meta)
                checks = kernel.check_block(fields, state, new, one, start["seed"], meta)
                verify(checks == store.sealed(path, digest)[0]["checks"], "changed prior checkpoint")
                action = "verified"
            else:
                gap = True
                fields, new, one, control = kernel.compute(initial, met, jax.device_put(state), meta, invoke, active)
                timing = store.elapsed(before)
                checks = kernel.check_block(fields, state, new, one, start["seed"], meta)
                digest = kernel.publish(
                    args.output / f"{arm}-{end}.pending", path, meta, fields, new, one, control, checks, timing
                )
                action = "published"
            state, previous = new, digest
            records[str(end)] = dict(action=action, report=digest, **store.elapsed(before))
            print(site, arm, action, end, int(state.clock), flush=True)
            del report["active"], fields
    verify(gap or args.resume, "empty run")


if __name__ == "__main__":
    parser = bulk.arguments(__doc__, ["base", "extra"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    arms(args.site, args.stage)
    bulk.job(args, SOURCES, run)
