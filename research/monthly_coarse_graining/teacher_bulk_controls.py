"""Independent uninstrumented D3 base trajectory, including a complete driver's day-one comparison."""

import numpy as np

from . import bridge_cold_audit as audit
from . import bridge_cold_run, hybrid_run
from . import compact_package as pkg
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_inputs as source
from .delivery_capture import verify

SOURCES = (*source.SOURCES, "teacher_bulk_controls")


def physical(args, record):
    """The uninstrumented 50-year trajectory never supplies state to a training run."""
    import jax

    native = source.successful(args.root, args.site, "native")
    folder = source.inputs(args.root, args.site)
    prior, record["native"] = bulk.receipt(native, "native", args.site, source.SOURCES)
    inputs, record["inputs"] = bulk.receipt(folder, "input", args.site, source.SOURCES)
    verify(inputs["paper"] == prior["paper"] and inputs["effective"] == prior["after"], "parameter match")
    verify(all(inputs["years"][0][k] == v for k, v in prior["weather"].items()), "original forcing")
    start, days, _, _ = source.load(folder, args.site, digest=record["inputs"])
    record.update(calls=[], builds={}, files={})
    try:
        bridge_cold_run.simulate(*jax.device_put((start, days)), "physical", (), record, args.output)
    except Exception:
        previous = record["calls"][-1]["clock"] if record["calls"] else 0
        record["first_unfinished_year"] = 1961 + previous // 17520
        raise
    daily = pkg.read_npz(args.output / "daily.npz", record["files"]["daily"])
    carry = pkg.read_npz(args.output / "day1.npz", record["files"]["day1"])
    native_end = pkg.read_npz(native / "day1.npz", prior["state"])
    verify(tuple(prior["fields"]) == hybrid_run.FIELDS, "ledger columns")
    record["ten"] = audit.ten(np.array(prior["ledger"]), bridge_cold_run.ledger(daily, inputs["seed_gC"])[:1])
    record["end"] = audit.fields_match(native_end, audit.carried(carry))
    verify(
        record["ten"]["passed"] and record["end"]["fields"] == 44 and not record["end"]["beyond"],
        "complete driver day-one mismatch",
    )


def read(root, site, inputs):
    if site in store.SITES:
        release = bulk.pilot()
        accepted = release["sites"][site]
        verify(inputs == accepted["inputs"], "pilot input")
        return store.sealed(root / bulk.D2 / site / "accept01", accepted["accept"])
    folder = source.successful(root, site, "physical")
    r, digest = bulk.receipt(folder, "physical", site, SOURCES)
    verify(r["inputs"] == inputs and r["ten"]["passed"] and r["end"]["beyond"] == 0, "control inputs")
    prior, _ = bulk.receipt(source.successful(root, site, "native"), "native", site, source.SOURCES, r["native"])
    verify(prior["before"] == prior["after"], "native control")
    return r, digest


if __name__ == "__main__":
    args = bulk.arguments(__doc__, ["physical"]).parse_args()
    bulk.scope(args.site, new=True)
    bulk.job(args, SOURCES, physical)
