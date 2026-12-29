"""Recreate each cold case from the independent paper deck and raw data on Explore1000."""

import ast
import hashlib
import json
import zipfile
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from jax_orchidee.driver import domain as native_driver
from jax_orchidee.driver import orchestration as driver
from jax_orchidee.driver.run_def_materialization import materialize_case_run_def_values
from research.monthly_coarse_graining import (
    archive_panel,
    bridge_cold_column,
    compact_driver,
    hybrid_run,
    multisoil_cache,
    multisoil_common,
    multisoil_input,
    multisoil_physical,
    multisoil_physics,
    native_return,
)
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import teacher50_source as source
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import domain, transition
from . import inventory as inv


def weather_reader(path):
    """Reuse exactly the five locked DIM2 helpers without importing an Atlas roster, result, or trainer."""
    with zipfile.ZipFile(path) as z:
        body = z.read("weather.src")
    verify(sha(body) == inv.SOLAR, "weather implementation")
    names = {"sun", "expand", "equal", "checked_days", "weather"}
    tree = ast.parse(body)
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    verify({f.name for f in tree.body} == names, "missing DIM2 checks")
    ns = dict(
        np=np,
        sha=sha,
        verify=verify,
        archive_panel=archive_panel,
        compact_driver=compact_driver,
        hybrid_run=hybrid_run,
        source=source,
        store=store,
        replace=replace,
        DAYS=(0, 91, 182, 273, 364),
    )
    exec(compile(tree, "atlas_weather.py", "exec"), ns)
    return ns["weather"]


def assets(rt, plan):
    records = {}
    for key, expected in plan["files"].items():
        path = rt / key
        verify(path.resolve() == path and path.is_relative_to(rt / "data"), "invalid raw input path")
        sig = archive_panel.signature(path)
        verify(all(sig[k] == expected[k] for k in ("size", "mtime_ns", "ctime_ns", "inode")), "modified " + key)
        if key.startswith("data/forcing/"):
            records[path.stem[-4:]] = dict(**sig, sha256=expected["sha256"])
    verify(len(records) == 50 and len(plan["files"]) == 66, "incomplete asset list")
    return records


def arrays_sha(fields):
    h = hashlib.sha256()
    for name, x in sorted(fields.items()):
        v = np.asarray(x)
        h.update(repr((name, v.dtype.str, v.shape)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def deck_for(rt, tr, row):
    paper = row["paper"]
    raw = rt / "assets/teacher_669_a403cd3/landpoints" / row["site"] / "used_run.def"
    verify(raw.resolve() == raw, "unexpected template")
    inv.pinned(raw, paper["used_sha"])
    values = materialize_case_run_def_values(base_used_run_def=raw, case_run_def=raw, base_is_fortran_used_truth=True)
    data = "".join(f"{k} = {values[k]}\n" for k in sorted(values)).encode()
    with zipfile.ZipFile(tr / "decks.zip") as z:
        verify(data == z.read(row["site"] + ".def") and sha(data) == paper["deck"], "effective deck mismatch")
    return data


TEMPLATES = "0cda370e43c405a79c663386087cd41db97a8b414914879dcc47aa60f9a0e668"


@lru_cache(maxsize=1)
def originals(rt):
    entries = json.loads(inv.pinned(rt / "assets/teacher_669_a403cd3/asset_manifest.json", TEMPLATES))
    rows = {r["landpoint_id"]: r["files"] for r in entries["landpoints"]}
    verify(len(rows) == 669, "paper template population")
    return rows


def templates(rt, s, origin):
    """Required by orchestration._read_reference_restart_template even on the fresh native path.

    Copy only the three original paper template files. No history, teacher time series or
    learned state. The actual empty column is built by bridge_cold_column.initialize.
    """
    ref = rt / "assets/teacher_669_a403cd3"
    pins = {}
    for owner in ("driver", "sechiba", "stomate"):
        name = owner + "_start.nc"
        item = originals(rt)[s][name]
        src = ref / "landpoints" / s / "reference" / name
        verify(
            src == ref / item["path"] and src == src.resolve() and src.stat().st_size == item["bytes"],
            "paper template origin",
        )
        data = inv.pinned(src, item["sha256"])
        with (origin / name).open("xb") as h:
            h.write(data)
        pins[name] = item["sha256"]
    return pins


def cold_inputs(rt, tr, row, temp, r):
    """Cold start with required reader templates. All three runtime restart inputs remain NONE."""
    s = row["site"]
    p = row["paper"]
    deck = deck_for(rt, tr, row)
    r.update(flags=transition.check_deck(deck), controls=multisoil_physics.audit_deck(deck))
    origin = temp / Path(p["used"]).parent
    verify(
        origin.is_relative_to(temp / "reference/OUT") and s in origin.parts and origin.resolve() == origin,
        "reference path",
    )
    origin.mkdir(parents=True)
    r.update(templates=templates(rt, s, origin), template_index=TEMPLATES)
    run = origin / "used_run.def"
    with run.open("xb") as h:
        h.write(deck)
    config = Path.cwd() / "configs/orchidee_man_250919.yaml"
    inv.pinned(config, inv.CONFIG)
    ctx = driver.prepare_paper_1961_driver_context(config, year=1961, used_run_def_path=run, reference_run_dir=origin)
    ctx = driver._paper_native_initialization_context(ctx, year=1961)
    verify(not ctx.first_step_bundle.missing_static_fields, "incomplete static fields")
    grid = ctx.first_step_bundle.domain
    verify(
        grid.nbindex == 1
        and np.array_equal(grid.lalo, [[row["latitude"], row["longitude"]]])
        and np.array_equal(
            grid.forcing_indices_zero_based, [[(179 + row["longitude"]) // 2, (89 - row["latitude"]) // 2]]
        ),
        "wrong grid",
    )
    r.update(
        effective=native_return.effective(ctx, p["parameter_readback"], p["arjv"]),
        date0=float(driver._source_clock_setup(ctx).runtime.binding.date0),
        forcing_indices=grid.forcing_indices_zero_based.tolist(),
    )
    start, payload = bridge_cold_column.initialize(ctx, p, admitted_textures=multisoil_common.CLASSES)
    mat = multisoil_input.materials(ctx, row["njsc"])
    fields = pkg.flatten(start)
    verify(len(fields) == 136 and int(start["column"].clock) == 0, "cold input")
    np.testing.assert_array_equal(start["column"].plant.carbon, 0.0)
    np.testing.assert_array_equal(start["params"], p["parameter_readback"])
    np.testing.assert_array_equal(start["site"].heat.njsc, [row["njsc"]])
    multisoil_physical.check_texture(start["site"], row["njsc"])
    multisoil_cache.check_properties(start, mat)
    for k, x in (("snowdz", 0.0), ("snowtemp", 273.15), ("snowrho", 50.0)):
        np.testing.assert_array_equal(start["site"].snow[k], x)
    verify(np.min(start["site"].water.dh) > 0, "invalid layer thickness")
    r.update(
        materials=mat,
        seed_gC=float(start["seed"][:12].sum()),
        initial=arrays_sha(fields),
        njsc=row["njsc"],
        tide=arrays_sha({"tide": start["site"].tide}),
        salinity=float(np.asarray(payload.salinity).item()),
    )
    start = pkg.rebuild(fields)
    return start, ctx, payload


def prepare(rt, tr, row, temp, r, records, weather):
    start, ctx, payload = cold_inputs(rt, tr, row, temp, r)
    r["stage"] = "weather"
    parts, years = [], []
    events = {}
    low, high = 1e6, 0.0
    for entry, raw, part in weather(ctx, payload, records):
        y = entry["year"]
        num = 1961 + len(parts)
        verify(y == num and entry["forcing_sha256"] == records[str(y)]["sha256"], "driver order or origin")
        entry.pop("forcing_path")
        entry.update(raw_hash=arrays_sha(raw), half_hash=arrays_sha(part))
        years.append(entry)
        low = min(low, float(part["temp_air"].min()))
        high = max(high, float(part["precip_snow"].max()))
        for e in domain.forcing_events(part["istp"], part["temp_air"], part["precip_snow"]):
            events.setdefault(e.reason, asdict(e))
        parts.append(part)
    verify(len(parts) == 50 and years[-1]["last"] == 876000, "full driver interval")
    r.update(
        years=years, min_air_K=low, max_snow=high, forcing_events=sorted(events.values(), key=lambda x: x["clock"])
    )
    if events:
        return start, None
    data = source.join(parts)
    days = source.check_weather(data, years, start)
    verify(days.met.shape == (18250, 48, 13) and int(days.end_clock[-1]) == 876000, "source window")
    return start, days


def raw_reader(tr, receipt, row, records):
    """Read the exact FP64 site columns. Never turn an absent or mismatched slice into zeros."""
    j = receipt["order"].index(row["site"])
    pair = ((179 + row["longitude"]) // 2, (89 - row["latitude"]) // 2)
    verify(tuple(receipt["indices"][j]) == pair and tuple(receipt["raw"]) == source.RAW, "column index")
    config = str((Path.cwd() / "configs/orchidee_man_250919.yaml").resolve())

    @lru_cache(maxsize=3)
    def read(config_path, year, land_indices_key):
        verify(config_path == config and land_indices_key == (pair,), "different physical point")
        rec = receipt["years"][str(year)]
        verify(rec["source"] == records[str(year)]["sha256"], "different forcing file")
        path = tr / "raw-01" / f"{year}.npy"
        verify(path.resolve() == path, "different column file")
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        verify(data.shape == (669, 13144) and data.dtype == np.float64, "column schema")
        a = data[j].copy()
        verify(sha(a.tobytes()) == rec["columns"][j], "column digest")
        fields = {k: b[:, None, None] for k, b in zip(source.RAW, a[:-4].reshape(9, 1460), strict=True)}
        return native_driver.PaperPointForcingCache(
            **fields, Areas=a[-4:-3, None], contfrac=a[-3:-2, None], Height_Lev1=float(a[-2]), Height_Levuv=float(a[-1])
        )

    return patch.object(native_driver, "_read_forcing_land_cache", read)
