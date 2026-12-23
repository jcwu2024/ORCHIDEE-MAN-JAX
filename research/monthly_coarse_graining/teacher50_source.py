"""D2. Export inputs before integration, with two independently checked weather paths."""

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import archive_panel, bridge_cold_input, compact_driver, native_return
from . import bridge_cold_native as native
from . import bridge_origin_teacher as origin
from . import compact_package as pkg
from . import teacher50_store as store
from .delivery_capture import prepare, sha, verify

SOURCES = (*store.SOURCES, "teacher50_source")
MANIFESTS = dict(
    zip(
        store.SITES,
        (
            "8781902a4e2915c5e80b57d030d4045c132be29b1ebfc31b19b0be2bf5cdeb89",
            "e4e6b0fa5364cc2bb0f68369064186f1b8e9c417bc7acd968006edb98706cf3d",
        ),
        strict=True,
    )
)
C1_WEATHER = "35173749656661883a3139f36fd3abcad5319bbc40b59c4885da54dc0f9b7fad"
RAW = ("Tair", "PSurf", "Qair", "Wind_E", "Wind_N", "SWdown", "LWdown", "Rainf", "Snowf")
STATIC = ("salinity", "tide_height")


def paper(root, site):
    """Only compare old configuration metadata. Never open an old restart."""
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference
    from jax_orchidee.driver.run_def_materialization import materialize_case_run_def_values, read_run_def_values

    store.scope(site)
    ref = resolve_paper_landpoint_reference(root, site)
    verify(ref.layout == "raw_server_copy", "paper reference")
    values = materialize_case_run_def_values(
        base_used_run_def=ref.used_run_def, case_run_def=ref.run_def, base_is_fortran_used_truth=True
    )
    verify(all(values[k] == "NONE" for k in native.NATIVE) and float(values["TIME_SKIP"]) == 0, "restart")
    original = read_run_def_values(ref.run_def)
    names = [k + "__00014" for k in native.NAMES]
    actual = [float(values[k]) for k in names]
    np.testing.assert_allclose(actual, [float(original[k]) for k in names], rtol=0, atol=1e-13)
    deck = "".join(f"{k} = {values[k]}\n" for k in sorted(values)).encode()
    config = sha((root / "configs/orchidee_man_250919.yaml").read_bytes())
    history = root / native.BUNDLE / site
    prior = json.loads(origin.verified(history / "manifest.json", MANIFESTS[site]))
    origin.verified(history / "used_run.def", prior["deck"])
    verify(prior["physics"] == native.PHYSICS and prior["package"] == store.PACKAGE, "previous delivery")
    verify(prior["site_code"] == prior["start"]["site"] == site and config == prior["config"], "site configuration")
    verify(
        prior["mode"] == "control" and sha(ref.run_def.read_bytes()) == prior["history"]["original_deck_sha256"],
        "original configuration",
    )
    np.testing.assert_array_equal(prior["start"]["parameter_readback"], actual[:4])
    old = read_run_def_values(history / "used_run.def")
    changes = sorted(k for k in old.keys() | values.keys() if old.get(k) != values.get(k))
    verify(changes in ([], ["VEGETATION_FILE"]) and values["IMPOSE_VEG"] == "y", ("changed settings", changes))
    proof = dict(
        site=site,
        year=1961,
        parameter_readback=actual[:4],
        arjv=actual[4],
        original=str(ref.run_def),
        original_sha=sha(ref.run_def.read_bytes()),
        used=str(ref.used_run_def),
        used_sha=sha(ref.used_run_def.read_bytes()),
        config=config,
        deck=sha(deck),
        previous_deck=prior["deck"],
        compared_keys=len(values),
        different_keys=changes,
        restart={k: values[k] for k in native.NATIVE},
    )
    return proof, deck


def suffix(root, proof):
    site = proof["site"]
    store.scope(site)
    if site == store.SITES[0]:
        folder = root / bridge_cold_input.OLD / site
        digest = bridge_cold_input.WEATHER[site]
    else:
        folder = root / origin.HOME / "scale/teacher/sites" / site / "attempt-01/weather" / site
        digest = C1_WEATHER
    report = json.loads(origin.verified(folder / "run.json", digest))
    record = report["inputs"]
    verify(
        record["config"] == proof["config"]
        and record["deck"] == proof["previous_deck"]
        and record["physics"] == native.PHYSICS
        and record["start"]["site"] == site
        and record["start"]["year"] == 1963
        and record["start"]["initial_clock"] == 35040
        and report["counts"] == [365] * 48,
        "previous weather",
    )
    return pkg.read_npz(folder / "atmosphere.npz", report["forcing"]), report["years"], digest


def fresh(root, ctx, payload):
    """Use only the source cursor at 1962 year end, never a model packet."""
    from jax_orchidee.driver import orchestration as d

    head, metadata = bridge_cold_input.collect(root, ctx, payload)
    previous = replace(d._source_clock_setup(ctx).runtime, last_applied_istp=np.int64(metadata[0]["last"]))
    ctx = compact_driver.rebind(ctx, previous, 1962)
    previous = replace(d._source_clock_setup(ctx).runtime, last_applied_istp=np.int64(metadata[1]["last"]))
    start = dict(
        year=1963,
        initial_clock=int(previous.last_applied_istp),
        forcing_sha256=archive_panel.stable_file(root / "data/forcing/cruncep_twodeg_1963.nc")["sha256"],
    )
    tail, years = compact_driver.collect(root, ctx, SimpleNamespace(source_clock_runtime=previous), start, [365] * 48)
    return head, metadata, tail, years


def join(parts):
    first = parts[0]
    for part in parts[1:]:
        verify(first.keys() == part.keys(), "weather schema")
        for key in STATIC:
            np.testing.assert_array_equal(part[key], first[key], strict=True)
    return {k: first[k] if k in STATIC else np.concatenate([p[k] for p in parts]) for k in first}


def check_weather(data, years, start, first_year=1961):
    n = len(years)
    verify(1961 <= first_year and n and first_year + n <= 2011, "weather interval")
    offset = (first_year - 1961) * 17520
    days = compact_driver.validate(data, [365] * n, offset)
    np.testing.assert_array_equal(data["tide_height"], start["site"].tide)
    if offset == 0:
        np.testing.assert_array_equal(data["qair"][0, 0], start["column"].fast.qsurf)
        np.testing.assert_array_equal(data["temp_air"][0, 0], start["column"].plant.t2m_month)
    for i, item in enumerate(years):
        clock = offset + i * 17520
        verify(
            item["year"] == first_year + i
            and item["first"] == clock + 1
            and item["last"] == clock + 17520
            and item["days"] == 365
            and np.all(days.air.ccanopy[i * 365 : (i + 1) * 365] == item["co2"]),
            "weather date / carbon dioxide",
        )
    archive_panel.verify_first_fields(data, years)
    return days


def raw_year(ctx, year, receipts):
    """Read native 6-hour samples in source order, before DIM2 interpolation."""
    from jax_orchidee.driver import domain

    grid = ctx.first_step_bundle.domain
    indices = tuple((int(i), int(j)) for i, j in grid.forcing_indices_zero_based)
    verify(grid.nbindex == len(indices) == 1, "expected a single land point")
    receipt = receipts[str(year)]
    path = Path(receipt["path"])
    archive_panel.stable_file(path, receipt)
    cache = domain._read_forcing_land_cache(str(Path(ctx.config_path).resolve()), year, indices)
    verify(not cache.is_watchout and not cache.daily_interpol, "unsupported raw forcing")
    values = {}
    for key in RAW:
        a = np.asarray(getattr(cache, key))
        verify(a.shape == (1460, 1, 1) and a.dtype == np.float64 and np.isfinite(a).all(), "source series " + key)
        values[key] = a.reshape(365, 4)
    for key in ("Height_Lev1", "Height_Levuv"):
        values[key] = np.full((365, 4), float(getattr(cache, key)))
    if year in (1961, 2010):
        for index in (0, 1459):
            public = domain.read_forcing_step(ctx.config_path, domain=grid, year=year, tstep=index)
            for key in values:
                np.testing.assert_array_equal(
                    values[key].flat[index], np.asarray(getattr(public, key)).item(), err_msg=key
                )
    archive_panel.stable_file(path, receipt)
    return values


def weather(args, report, ctx, start, payload):
    root, site = args.root, args.site
    tail, years, report["prior_weather"] = suffix(root, report["paper"])
    if site == store.SITES[0]:
        folder = root / origin.HOME / "cold1961/021/input02"
        archived, _, proof = bridge_cold_input.load(root, folder, site, full=False)
        ref = origin.locked(site)["inputs"]
        verify(
            proof["report"] == ref["report"]
            and proof["initial"] == ref["initial"]
            and proof["forcing"] == ref["forcing"]
            and report["prior_weather"] == ref["suffix"],
            "D1 weather",
        )
        store.equal(pkg.flatten(start), pkg.flatten(archived))
        head = pkg.read_npz(folder / "weather.npz", proof["forcing"])
        meta = json.loads(origin.verified(folder / "run.json", proof["report"]))["years"]
        report.update(path="reuse", initial_exact=len(pkg.flatten(archived)), prior_input=proof["report"])
    else:
        head, meta, computed, observed = fresh(root, ctx, payload)
        store.equal(computed, tail)
        verify(observed == years, "weather history changed")
        report.update(path="fresh", suffix_exact=len(computed))
        tail, years = computed, observed
    return join([head, tail]), meta + years


def produce(args, report):
    from jax_orchidee.driver import orchestration as d

    from . import bridge_cold_column

    records, report["files"] = store.checked_files(args.root, args.files)
    proof, deck = paper(args.root, args.site)
    report.update(paper=proof, fields=list(RAW))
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
    data, years = weather(args, report, ctx, start, payload)
    verify(
        len(years) == 50 and all(item["forcing_sha256"] == records[str(item["year"])]["sha256"] for item in years),
        "annual weather source",
    )
    check_weather(data, years, start)
    report.update(weather=store.elapsed(before), years=years, blocks={})
    before = perf_counter(), process_time()
    for i, end in enumerate(store.ENDS):
        rows = slice(store.DAYS * i, store.DAYS * (i + 1))
        half = {k: v if k in STATIC else v[rows] for k, v in data.items()}
        src = [raw_year(ctx, year, records) for year in range(end - 4, end + 1)]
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
    verify(store.checked_files(args.root, args.files)[1] == report["files"], "source receipt changed")


def load(folder, site, last=2010, *, digest=None, with_raw=False):
    """Only the requested complete five-year prefix is opened."""
    store.scope(site)
    verify(last in store.ENDS, "weather cutoff")
    record, actual = store.receipt(folder, "input", site, SOURCES, digest)
    verify(
        record["initial_clock"] == 0 and record["paper"]["site"] == site and record["years"][-1]["last"] == 876000,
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
                set(block) == {*RAW, "Height_Lev1", "Height_Levuv"}
                and all(
                    x.shape == (store.DAYS, 4) and x.dtype == np.float64 and np.isfinite(x).all()
                    for x in block.values()
                ),
                "source sample schema",
            )
            raw.append(block)
    days = check_weather(join(parts), record["years"][: last - 1960], start)
    raw = {k: np.concatenate([p[k] for p in raw]) for k in raw[0]} if raw else None
    return start, days, raw, actual


if __name__ == "__main__":
    parser = store.new_parser(__doc__)
    parser.add_argument("--files", type=Path, required=True)
    store.job(parser.parse_args(), "input", SOURCES, produce)
