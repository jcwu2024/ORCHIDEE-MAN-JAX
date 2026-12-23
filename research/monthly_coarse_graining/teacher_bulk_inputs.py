"""D3 inputs and complete driver day 1 for training stations, on the original noleap clock."""

import csv
import json
from time import perf_counter, process_time

import numpy as np

from . import archive_panel, bridge_cold_input, hybrid_run, native_return
from . import bridge_cold_audit as audit
from . import bridge_cold_native as native
from . import compact_package as pkg
from . import teacher50_source as source
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_sources as sources
from .delivery_capture import prepare, verify

FILES = "02fbdaba0c4885073404965a3b8359d8b0aebd2d37e8092881a08a0b9656a39b"
DECKS = "83d4174bcf4093dea6ab7561a6d7a7ae9ce7597ce427aad5776e037f897da29b"
SOURCES = tuple(
    dict.fromkeys(
        (
            *bulk.SOURCES,
            *source.SOURCES,
            *hybrid_run.SOURCES,
            "parameter_inventory",
            "teacher50_parameters",
            "teacher_bulk_sources",
            "teacher_bulk_inputs",
        )
    )
)


def checked_files(root):
    record, digest = bulk.receipt(root / bulk.OUT / "files-01", "files", None, bulk.SOURCES, FILES)
    archive_panel.stable_file(root / "configs/orchidee_man_250919.yaml", record["config"])
    verify(list(record["years"]) == list(map(str, store.YEARS)), "all weather years")
    for k, item in record["years"].items():
        archive_panel.stable_file(root / f"data/forcing/cruncep_twodeg_{k}.nc", item)
    return record["years"], digest


def original(root, site):
    bulk.scope(site, new=True)
    raw = store.origin.verified(sources.TABLE, DECKS)
    table = {r["site"]: r for r in csv.DictReader(raw.decode().splitlines(), delimiter="\t")}
    verify(tuple(table) == bulk.SITES, "source list")
    proof, deck, _ = sources.paper(root, site)
    row = table[site]
    verify(
        row["deck"] == proof["deck"] and row["original"] == proof["original_sha"] and row["used"] == proof["used_sha"],
        "paper file mismatch",
    )
    proof.update(inventory=DECKS, suffix=row["suffix"], prior_weather=row["report"])
    return proof, deck


def weather(args, report, ctx, payload):
    """Always run the source clock from 1961. Reuse only checked exogenous inputs."""
    site, root = args.site, args.root
    proof = report["paper"]
    if proof["suffix"] == "fresh":
        head, meta, tail, years = source.fresh(root, ctx, payload)
        report["path"] = "fresh"
    else:
        head, meta = bridge_cold_input.collect(root, ctx, payload)
        path = root / proof["suffix"]
        record = json.loads(store.origin.verified(path / "run.json", proof["prior_weather"]))
        initial = record["inputs"]["start"]
        verify(
            initial["site"] == site
            and initial["year"] == 1963
            and initial["initial_clock"] == 35040
            and record["counts"] == [365] * 48
            and record["physics"] == native.PHYSICS
            and record["inputs"]["config"] == proof["config"],
            "prior forcing",
        )
        np.testing.assert_array_equal(initial["parameter_readback"], proof["parameter_readback"])
        tail = pkg.read_npz(path / "atmosphere.npz", record["forcing"])
        years = record["years"]
        report["path"] = "suffix48"
    return source.join([head, tail]), meta + years


def produce(args, report):
    from jax_orchidee.driver import orchestration as d

    from . import bridge_cold_column

    records, report["files"] = checked_files(args.root)
    proof, deck = original(args.root, args.site)
    verify(
        archive_panel.stable_file(args.root / "configs/orchidee_man_250919.yaml")["sha256"] == proof["config"], "config"
    )
    report.update(paper=proof, fields=list(source.RAW))
    before = perf_counter(), process_time()
    _, ctx, report["checks"] = prepare(args.root, args.output, proof, deck, 1.0)
    ctx = d._paper_native_initialization_context(ctx, year=1961)
    verify(not ctx.first_step_bundle.missing_static_fields, "incomplete static fields")
    report["effective"] = native_return.effective(ctx, proof["parameter_readback"], proof["arjv"])
    start, payload = bridge_cold_column.initialize(ctx, proof)
    initial = pkg.flatten(start)
    verify(len(initial) == 136, "initial schema")
    report.update(
        initial=store.saved(args.output / "initial.npz", initial),
        initial_clock=int(start["column"].clock),
        forcing_indices=ctx.first_step_bundle.domain.forcing_indices_zero_based.tolist(),
        date0=float(d._source_clock_setup(ctx).runtime.binding.date0),
        seed_gC=float(start["seed"][:12].sum()),
        prepare=store.elapsed(before),
    )
    print(args.site, "initial", report["prepare"], flush=True)
    before = perf_counter(), process_time()
    data, years = weather(args, report, ctx, payload)
    verify(
        len(years) == 50 and all(item["forcing_sha256"] == records[str(item["year"])]["sha256"] for item in years),
        "annual weather source",
    )
    source.check_weather(data, years, start)
    report.update(weather=store.elapsed(before), years=years, blocks={})
    before = perf_counter(), process_time()
    for i, end in enumerate(store.ENDS):
        rows = slice(store.DAYS * i, store.DAYS * (i + 1))
        half = {k: v if k in source.STATIC else v[rows] for k, v in data.items()}
        src = [source.raw_year(ctx, year, records) for year in range(end - 4, end + 1)]
        raw = {k: np.concatenate([p[k] for p in src]) for k in src[0]}
        for key, height in (("zlev", "Height_Lev1"), ("zlevuv", "Height_Levuv")):
            np.testing.assert_array_equal(half[key], np.repeat(raw[height], 12, axis=1))
        report["blocks"][str(end)] = dict(
            first=end - 4,
            last=end,
            raw=store.saved(args.output / f"raw-{end}.npz", raw),
            half=store.saved(args.output / f"half-{end}.npz", half),
        )
        print(args.site, "stored through", end, flush=True)
    report.update(raw_and_write=store.elapsed(before))
    verify(checked_files(args.root)[1] == report["files"], "source receipt changed")


def first(args, record):
    """Run the accepted paper driver's first day, independent of the compact column."""
    import jax

    proof, deck = original(args.root, args.site)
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


def load(folder, site, last=2010, *, digest=None, with_raw=False):
    """Only the requested complete five-year prefix is opened."""
    bulk.scope(site)
    if site in store.SITES:
        pin = bulk.pilot()["sites"][site]["inputs"]
        verify(digest is None or digest == pin, "pilot input")
        return source.load(folder, site, last, digest=pin, with_raw=with_raw)
    verify(last in store.ENDS, "weather cutoff")
    record, actual = bulk.receipt(folder, "input", site, SOURCES, digest)
    verify(
        record["initial_clock"] == 0
        and record["paper"]["site"] == site
        and record["years"][-1]["last"] == 876000
        and record["files"] == FILES
        and record["paper"]["inventory"] == DECKS,
        "start or source site",
    )
    start = pkg.rebuild(pkg.read_npz(folder / "initial.npz", record["initial"]))
    verify(start.keys() == {"site", "column", "seed", "params"} and int(start["column"].clock) == 0, "origin")
    np.testing.assert_array_equal(start["column"].plant.carbon, 0)
    np.testing.assert_array_equal(start["params"], record["paper"]["parameter_readback"])
    np.testing.assert_array_equal(start["site"].arjv, record["paper"]["arjv"])
    parts, raw = [], []
    for end in store.ENDS[: store.ENDS.index(last) + 1]:
        item = record["blocks"][str(end)]
        verify((item["first"], item["last"]) == (end - 4, end), "weather block")
        parts.append(pkg.read_npz(folder / f"half-{end}.npz", item["half"]))
        if with_raw:
            block = pkg.read_npz(folder / f"raw-{end}.npz", item["raw"])
            verify(
                set(block) == {*source.RAW, "Height_Lev1", "Height_Levuv"}
                and all(
                    x.shape == (store.DAYS, 4) and x.dtype == np.float64 and np.isfinite(x).all()
                    for x in block.values()
                ),
                "source sample schema",
            )
            raw.append(block)
    days = source.check_weather(source.join(parts), record["years"][: last - 1960], start)
    raw = {k: np.concatenate([p[k] for p in raw]) for k in raw[0]} if raw else None
    return start, days, raw, actual


def successful(root, site, stage):
    matches = [p for p in bulk.station(root, site).glob(stage + "-[0-9][0-9]") if (p / "complete.json").is_file()]
    verify(len(matches) == 1, "expected one successful " + stage)
    return matches[0]


def inputs(root, site):
    bulk.scope(site)
    if site in store.SITES:
        return root / bulk.D2 / site / "input01"
    return successful(root, site, "input")


if __name__ == "__main__":
    args = bulk.arguments(__doc__, ["input", "native"]).parse_args()
    bulk.scope(args.site, new=True)
    bulk.job(args, SOURCES, produce if args.stage == "input" else first)
