"""Read 14 frozen half-hour inlets. Never integrate a day or alter a checkpoint."""

import json
import os
from unittest.mock import patch

import jax

from jax_orchidee.sechiba import diffuco as df
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import feedback as fb
from . import portable, quota

TRACE = "59916c202df770765175f7982c0f9119b1b560b643d09bf27ee4e643a1cfbf7b"
SCRIPT = "f8a372ca9f26a75a151f52a1b60d3ffadfb066af38b2bb98ac006b51ff0a6e98"
NAMES = ("same", "previous_surface", "qsurf", "both", "all_recorded")


def rebuild(template, fields):
    """Use types from the authenticated cold case but populate every leaf from the actual preceding half-hour."""
    names = set()

    def entry(path, _):
        key = ".".join(p.key if isinstance(p, jax.tree_util.DictKey) else p.name for p in path)
        names.add(key)
        return fields[key]

    answer = jax.tree_util.tree_map_with_path(entry, template)
    verify(names == set(fields), "inlet layout")
    return answer


def vary(e, windows, k, mode):
    """One-factor swaps. Surface temperature comes from the preceding step, humidity from this inlet."""
    verify(k in fb.CLOCKS and k > 1 and mode in NAMES, "unexpected aperture")
    f = e["fast"]
    p = e["plant"]
    if mode in ("previous_surface", "both", "all_recorded"):
        f = f._replace(ground_temperature=fb.item(windows, k - 1, "temp_sol"))
    if mode in ("qsurf", "both", "all_recorded"):
        f = f._replace(qsurf=fb.item(windows, k, "qsurf"))
    if mode == "all_recorded":
        f = f._replace(humrel=fb.item(windows, k, "humrel"))
        p = p._replace(**{key: fb.item(windows, k, key) for key in fb.SWAPS[2:]})
    return dict(e, fast=f, plant=p)


def aero(site, e):
    call = df.diffuco_aero_explicit
    detail = {}

    def observe(**kw):
        result = call(**kw)
        detail.update(
            zri=result.zri[0],
            neutral=result.cd_neut[0],
            unfloored=result.cd_tmp[0],
            floor=result.q_cdrag[0] > result.cd_tmp[0],
            stable=result.zri[0] >= 0.0,
        )
        return result

    with patch.object(df, "diffuco_aero_explicit", observe):
        a = fb.measured(site, e)
    return a, detail


def compare(kit, home):
    verify(
        not os.getenv("SLURM_JOB_ID")
        and sha(portable.REPO.joinpath("research/compact_physics/supply/feedback.py").read_bytes()) == SCRIPT,
        "isolated free diagnostic only",
    )
    d = quota.RT / "outputs/research" / ("compact-feedback-" + SCRIPT[:12]) / "feedback-01"
    r = json.loads(portable.decode(d / "run.json", TRACE))
    verify(
        r["script"] == SCRIPT
        and r["clocks"] == list(fb.CLOCKS)
        and not r["anchors"]["day1"]["recorded"]["bits_different"]
        and not r["anchors"]["1961"]["recorded"]["bits_different"],
        "wrong trajectory",
    )
    case, w = fb.read_control(kit)
    days, _ = case.met()
    site = case.start["site"]
    col = case.start["column"]
    template = dict(
        plant=col.plant,
        inundation=col.inundation,
        air=jax.tree.map(lambda v: v[0, 0], days.air),
        fast=col.fast,
        liq=col.fast.soil.soil.mc,
    )
    stack = rebuild(template, fb.pkg.read_npz(d / "entries.npz", r["entry_pin"]))
    old = fb.pkg.read_npz(d / "steps.npz", r["detail_pin"])
    example = fb.row_at(stack, 0)
    calculate, build = fb.checked(aero, site, example)
    control, zero_build = fb.checked(fb.measured, site, example)
    records = {}
    checks = {}
    for j, k in enumerate(fb.CLOCKS):
        entry = fb.row_at(stack, j)
        i = r["trace"]["rows"].index(f"k{k}")
        for name in NAMES:
            key = f"k{k}_{name}"
            e = vary(entry, w, k, name)
            ordinary = control(e)
            measured, detail = calculate(e)
            # Use the original uninstrumented values for all swapped responses.
            summary = fb.summary(e, ordinary)
            records[key] = dict(**summary, diagnostic=detail)
            checks[key] = dict(observer=fb.delta(ordinary, measured))
            if name == "same":
                checks[key]["source"] = fb.control.delta({s: v[i] for s, v in old.items()}, fb.pkg.flatten(summary))
    out = fb.pkg.flatten(fb.stack(list(records.values())))
    return dict(
        trace=TRACE,
        names=list(records),
        checks=checks,
        build=build,
        zero_build=zero_build,
        first=fb.CLOCKS[0],
        last=fb.CLOCKS[-1],
        steps=len(records),
        integrated_days=0,
        pin=fb.save(home, "surface", out),
        release=False,
    )
