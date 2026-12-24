"""D5. Rebuild true static fields, 1961 origin and raw/half-hour 50-year forcing."""

from time import perf_counter, process_time

import numpy as np

from . import archive_panel, native_return
from . import compact_package as pkg
from . import multisoil_common as common
from . import teacher50_source as source
from . import teacher50_store as store
from .delivery_capture import prepare, verify

FILES = "02fbdaba0c4885073404965a3b8359d8b0aebd2d37e8092881a08a0b9656a39b"
SOURCES = (
    "multisoil_common",
    "multisoil_input",
    "bridge_cold_column",
    "compact_prepare",
    "compact_water",
    "compact_heat",
    "compact_surface",
    "compact_driver",
    "native_carbon_inputs",
    "compact_package",
    "bridge_cold_input",
    "bridge_cold_native",
    "delivery_capture",
    "teacher50_source",
    "teacher50_store",
    "archive_panel",
    "teacher50_inventory",
    "native_return",
    "compact_carbon",
    "compact_exchange",
)


def materials(ctx, njsc):
    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.sechiba import hydrol as hy
    from jax_orchidee.sechiba import thermosoil as th

    verify(not d.parse_run_def_bool(ctx.run_def_values.get("use_refSOC_hydrol", "FALSE")), "SOC-adjusted hydrology")
    values = d._prepared_hydrol_soil_parameters(ctx)
    index = int(njsc) - 1
    result = {}
    for key, table in hy._HYDROL_SOIL_PARAMETER_DEFAULTS.items():
        active = np.asarray(getattr(values, key))
        np.testing.assert_array_equal(active, table, err_msg="non-default USDA table " + key)
        result[key] = float(active[index])
    result.update(
        porosity=float(th.SMCMAX_USDA[index]),
        quartz=float(th.QZ_USDA[index]),
        dry_solid_capacity=float(th.SO_CAPA_DRY_NS_USDA[index]),
    )
    verify(result["porosity"] == result["mcs_mineral"], "hydraulic / thermal mineral porosity")
    return result


def checked_files(root):
    record, digest = store.sealed(root / common.roster.BASE / "teacher_bulk_f660541f/files-01", FILES)
    archive_panel.stable_file(root / "configs/orchidee_man_250919.yaml", record["config"])
    verify(list(record["years"]) == list(map(str, store.YEARS)), "all weather years")
    for k, item in record["years"].items():
        archive_panel.stable_file(root / f"data/forcing/cruncep_twodeg_{k}.nc", item)
    return record["years"], digest


def produce(args, report):
    from jax_orchidee.driver import orchestration as d

    from . import bridge_cold_column

    records, report["files"] = checked_files(args.root)
    proof, deck = common.paper(args.root, args.site)
    verify(
        archive_panel.stable_file(args.root / "configs/orchidee_man_250919.yaml")["sha256"] == proof["config"], "config"
    )
    report.update(paper=proof, fields=list(source.RAW))
    before = perf_counter(), process_time()
    _, ctx, report["checks"] = prepare(args.root, args.output, proof, deck, 1.0)
    ctx = d._paper_native_initialization_context(ctx, year=1961)
    verify(not ctx.first_step_bundle.missing_static_fields, "incomplete static fields")
    report["effective"] = native_return.effective(ctx, proof["parameter_readback"], proof["arjv"])
    start, payload = bridge_cold_column.initialize(ctx, proof, admitted_textures=common.CLASSES)
    np.testing.assert_array_equal(start["site"].heat.njsc, [report["njsc"]])
    report["materials"] = materials(ctx, report["njsc"])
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
    head, meta, tail, rest = source.fresh(args.root, ctx, payload)
    data, years = source.join([head, tail]), meta + rest
    report["path"] = "fresh"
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


def load(folder, site, last=2010, *, digest=None, with_raw=False):
    """Read only the requested verified prefix."""
    verify(last in store.ENDS, "weather cutoff")
    record, actual = common.verified(folder, site, "input", digest)
    verify(
        record["initial_clock"] == 0
        and record["paper"]["site"] == site
        and record["years"][-1]["last"] == 876000
        and record["files"] == FILES,
        "origin identity",
    )
    start = pkg.rebuild(pkg.read_npz(folder / "initial.npz", record["initial"]))
    verify(start.keys() == {"site", "column", "seed", "params"} and int(start["column"].clock) == 0, "origin")
    np.testing.assert_array_equal(start["column"].plant.carbon, 0)
    np.testing.assert_array_equal(start["site"].heat.njsc, [record["njsc"]])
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


if __name__ == "__main__":
    args = common.parser(__doc__).parse_args()
    common.job(args, "input", SOURCES, produce)
