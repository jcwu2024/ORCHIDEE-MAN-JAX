"""Lightweight archive-only projections of the signed original 28-day references.

Use no forward call, training file or holdout outcome. The selected
post-step vectors are the same as renewal.native_index. No projection can
be used to restart a physical trajectory.
"""

import argparse
import io
import pickle
import time
import zipfile
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.monthly_coarse_graining import compact_heat, compact_surface
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import references
from ..renewal import native_index, perturbed, records
from . import host_packets


def surface(packet):
    """Host view of compact_surface:68-93. Only unassigned PFT1 is masked."""
    fields = packet.fields_by_component
    d = fields["diffuco_previous_step_state"]
    v = fields["slowproc_stomate_previous_step_state"]["veget_max"]
    verify(v.shape == (1, 14) and v[0, 13] == 1 and not np.any(v[:, :13]), "active PFT")
    for k in ("frac_snow_veg", "frac_snow_nobio"):
        verify(not np.any(d[k]), "snow-covered archive needs a different projection")
    albedo = fields["driver_previous_step_state"]["albedo"]
    np.testing.assert_array_equal(albedo, fields["enerbil_previous_step_state"]["albedo"])
    rough = np.take(d["roughheight_pft"], [0, 13], axis=1)
    verify(np.isnan(rough[0, 0]) and np.isfinite(rough[0, 1]), "bare roughness slot")
    rough[:, 0] = 0.0
    return compact_surface.CompactSurfaceState(
        albedo=albedo,
        roughheight_pft=rough,
        emis=compact_surface.cv.condveg_main_emissivity(1, emis_scal=1.0),
        **{k: d[k] for k in ("z0m", "z0h", "roughheight", "frac_snow_veg", "frac_snow_nobio")},
    )


def checkpoint(folder, name, pin, clock, tstep, cls):
    p = host_packets.read(folder / (name + ".pkl"), pin)
    rt = p.source_clock_runtime
    verify(
        int(rt.last_applied_istp) == clock
        and int(p.tstep) == tstep
        and rt.binding.calendar == "noleap"
        and rt.binding.dt == 1800
        and rt.binding.date0 == 715765,
        "off-clock native packet",
    )
    np.testing.assert_array_equal(np.ravel(p.fields_by_component["hydrol_previous_step_state"]["njsc"]), [cls])
    return p


def projection(plan, origins, key):
    verify(key in origins and plan["sites"][key]["isolation"] in ("train", "dev"), "no trained model outcomes")
    # Repeated calls to check the same packet need not read it twice.
    with (
        patch.object(pairs, "checkpoint", lru_cache(maxsize=3)(checkpoint)),
        patch.object(compact_heat, "jnp", np),
        patch.object(compact_surface.cv, "jnp", np),
        patch.object(compact_surface, "compact_surface_state_from_packet", surface),
    ):
        meta, fields = native_index.fetch(plan, origins, key)
    meta["role"] = plan["sites"][key]["isolation"]
    return meta, fields


def crosscheck(plan, origins, key):
    m, table = projection(plan, origins, key)
    cache = records.data(perturbed.BASE / "index.json", perturbed.TOKEN)[key]
    verify(
        cache["role"] == m["role"]
        and cache["pin"] == m["pin"]
        and cache["ledger"] == m["ledger"]
        and cache["annual"] == m["annual"]
        and cache["signature"] == m["signature"],
        "different stored projection",
    )
    return m["signature"], sum(x.nbytes for x in table.values())


def read_group(group, folder, role, key):
    entry = group["items"][key]
    verify(role in ("train", "dev") and entry["role"] == role and not group["release"], "reference isolation")
    if entry.get("cached"):
        return native_index.read(perturbed.BASE, key, perturbed.TOKEN)[:2]
    with zipfile.ZipFile(folder / (role + ".zip")) as file:
        raw = file.read(key + ".npz")
    verify(sha(raw) == entry["packet"], "annual snapshot")
    with np.load(io.BytesIO(raw), allow_pickle=False) as buf:
        table = dict(buf)
    verify(records.tree_signature(table) == entry["signature"], "changed annual numbers")
    return entry, table


def build(folder):
    import jax

    # The project imports JAX constants. Disable tracing and implicit
    # transfers while reading the records, including the nine controls.
    with jax.no_tracing(), jax.transfer_guard("disallow"):
        return tables(folder)


def tables(folder):
    plan, origins, official = references.read(native_index.ROOT.parents[2], native_index.OLD)
    cached = records.data(perturbed.BASE / "index.json", perturbed.TOKEN)
    controls = {}
    for key in native_index.CASES[:-1]:
        controls[key] = crosscheck(plan, origins, key)
    verify(len(controls) == 9, "missing reference controls")
    folder.mkdir()
    items, failures = {}, {}
    packs = {}
    for role in ("train", "dev"):
        dest = folder / (role + ".zip")
        with zipfile.ZipFile(dest, "x") as stream:
            for key in sorted(origins):
                if plan["sites"][key]["isolation"] != role:
                    continue
                try:
                    if key in controls:
                        item = cached[key]
                        items[key] = dict(role=role, pin=item["pin"], cached=True, signature=item["signature"])
                        continue
                    start = time.perf_counter()
                    meta, data = projection(plan, origins, key)
                    verify(meta["role"] == role and meta["pin"] == origins[key]["run_sha"], "source pin")
                    obj = io.BytesIO()
                    np.savez_compressed(obj, **data)
                    buf = obj.getvalue()
                    stream.writestr(zipfile.ZipInfo(key + ".npz"), buf)
                    items[key] = dict(meta, packet=sha(buf), cached=False)
                    print(key, meta["platform"], len(buf), round(time.perf_counter() - start, 2), flush=True)
                except (AssertionError, ValueError, OSError, KeyError, pickle.UnpicklingError) as exc:
                    failures[key] = str(exc)
                    print("isolated", key, str(exc)[:180], flush=True)
        packs[role] = sha(dest.read_bytes())
    verify(set(items) | set(failures) == set(origins) and not (set(items) & set(failures)), "scope")
    index = dict(
        controls=controls,
        engine=references.ENGINE,
        packs=packs,
        items=items,
        failures=failures,
        daily_only=sorted(set(official) - set(origins)),
        release=False,
        tracing=False,
    )
    pin = records.write(folder / "index.json", records.encode(index))
    print("items", len(items), "errors", len(failures), pin, flush=True)
    return pin


def load(folder, pin):
    data = records.data(folder / "index.json", pin)
    verify(data["engine"] == references.ENGINE and not data["release"] and not data["tracing"], "index")
    for role in ("train", "dev"):
        verify(sha((folder / (role + ".zip")).read_bytes()) == data["packs"][role], "cache pack")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    spec = parser.parse_args()
    build(spec.folder.resolve())
