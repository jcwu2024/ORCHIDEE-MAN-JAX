"""D2 independent controls for the training site without a prior cold run."""

from pathlib import Path

import numpy as np

from . import bridge_cold_audit as audit
from . import bridge_cold_native as native
from . import bridge_cold_run, hybrid_run, native_return
from . import compact_package as pkg
from . import teacher50_source as source
from . import teacher50_store as store
from .delivery_capture import prepare, verify

SOURCES = tuple(dict.fromkeys((*source.SOURCES, *hybrid_run.SOURCES, "teacher50_reference")))


def first(args, record):
    """Run the accepted paper driver's first day, independent of the compact column."""
    import jax

    proof, deck = source.paper(args.root, args.site)
    config, ctx, checks = prepare(args.root, args.output, proof, deck, 1.0)
    params, arjv = proof["parameter_readback"], proof["arjv"]
    record.update(paper=proof, before=native_return.effective(ctx, params, arjv), checks=checks)
    result, trace = native.first_day(config, ctx, args.output)
    state = result.day_end_state
    jax.block_until_ready(state.fields_by_component)
    verify(int(state.source_clock_runtime.last_applied_istp) == 48 and int(state.tstep) == 47, "day-one clock")
    verify(
        trace["mode"] == "cold_start_no_restart"
        and trace["first_istp"] == 1
        and trace["initial_carbon"] == 0
        and trace["pre_main_lai"] == 0
        and trace["pre_main_veget"] == 1,
        "original start",
    )
    row = np.asarray(hybrid_run.daily(result))[None]
    record.update(
        trace=trace,
        after=native_return.effective(result.prepared_context, params, arjv),
        weather=hybrid_run.source_year(args.root, result.prepared_context, 1961, 0),
        audit=hybrid_run.audit(row, 0.0),
        ledger=row.tolist(),
        fields=hybrid_run.FIELDS,
        state=store.saved(args.output / "day1.npz", audit.packet_fields(state)),
    )
    verify(record["before"] == record["after"], "effective physical parameters changed")


def physical(args, record):
    """Reference without the training readout. Only its first day also has a full-driver control."""
    import jax

    prior, record["native"] = store.receipt(args.native, "native", args.site, SOURCES)
    inputs, record["inputs"] = store.receipt(args.inputs, "input", args.site, source.SOURCES)
    verify(inputs["paper"] == prior["paper"] and inputs["effective"] == prior["after"], "parameter match")
    verify(all(inputs["years"][0][k] == v for k, v in prior["weather"].items()), "original forcing")
    start, days, _, _ = source.load(args.inputs, args.site, digest=record["inputs"])
    record.update(calls=[], builds={}, files={})
    bridge_cold_run.simulate(*jax.device_put((start, days)), "physical", (), record, args.output)
    daily = pkg.read_npz(args.output / "daily.npz", record["files"]["daily"])
    carry = pkg.read_npz(args.output / "day1.npz", record["files"]["day1"])
    native_end = pkg.read_npz(args.native / "day1.npz", prior["state"])
    verify(tuple(prior["fields"]) == hybrid_run.FIELDS, "ledger columns")
    record["ten"] = audit.ten(np.array(prior["ledger"]), bridge_cold_run.ledger(daily, inputs["seed_gC"])[:1])
    record["end"] = audit.fields_match(native_end, audit.carried(carry))
    verify(record["ten"]["passed"] and not record["end"]["beyond"], "complete driver day-one mismatch")


if __name__ == "__main__":
    parser = store.new_parser(__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    verify(args.site == store.SITES[1] and (args.inputs is None) == (args.native is None), "281 controls only")
    if args.inputs is None:
        store.job(args, "native", SOURCES, first)
    else:
        store.job(args, "physical", SOURCES, physical)
