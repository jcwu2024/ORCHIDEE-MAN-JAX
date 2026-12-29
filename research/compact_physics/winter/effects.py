"""Fixed-input, temperature continuity and snow diagnostics. No rescue trajectories."""

import numpy as np

from jax_orchidee.sechiba.hydrol import USDA_MCR

from ..global_validation.domain_readback import require
from . import clocks, compare, findings
from .records import digest, join


def anchor(case, experiment):
    file = experiment.archive.folder / case.home / "run.json"
    require(
        experiment.meta["anchor"] == digest(file.read_bytes())
        and experiment.meta["diagnostic"]
        and experiment.meta["input"] == case.meta["input"]
        and not experiment.meta["release"],
        "wrong diagnostic parent",
    )


def split(z, key):
    return {k.removeprefix(key + "."): v for k, v in z.items() if k.startswith(key + ".")}


def fixed(case, replay):
    """Keep continuous vs detached, detached zero, old and AE-only changes separate."""
    anchor(case, replay)
    w = replay.read("fixed")
    k = w["clock"]
    np.testing.assert_array_equal(k, np.r_[49:97, 18769:18817])
    fields = split(w, "same")
    comparisons = {}
    for mode in ("live", "zero", "old", "scaled"):
        other = split(w, mode)
        score = findings.bits(fields, other)
        delta = {key: compare.compare(fields[key], other[key], k) for key in fields}
        first = {
            key: int(k[np.flatnonzero(clocks.changed(fields[key], other[key]))[0]]) for key in score["differences"]
        }
        comparisons[mode] = dict(
            **score, first=first, over=sum(v["over"] for v in delta.values()), peaks={key: delta[key] for key in first}
        )
    require(not comparisons["zero"]["differences"] and replay.meta["ctrl_exact"], "replay changed")
    legacy = findings.bits(split(w, "old"), split(w, "scaled"))
    gate = (w["tile"] > 1e-8) != (w["grid"] > 1e-8)
    details = {}
    for t in (49, 18791, 18792):
        i = int(np.searchsorted(k, t))
        details[t] = dict(
            grid=w["grid"][i].item(),
            tile=w["tile"][i].item(),
            limit=w["cap"][i].item(),
            flux={key: w[key + ".soilflx"][i].item() for key in ("live", "same", "old", "scaled")},
        )
    return dict(
        controls=replay.meta["exact"],
        comparison=comparisons,
        scale_effect=legacy,
        active_switches=k[gate].tolist(),
        ae_grid_gap=compare.peak(w["tile"] - w["grid"]),
        samples=details,
        clocks=int(k.size),
        same_drive_only=True,
        release=False,
    )


def grain(case, replay, full):
    anchor(case, replay)
    w = replay.read("diagnostic")
    np.testing.assert_array_equal(w["clock"], np.arange(9530, 9553))
    x, y = case.read("window"), full.read("window")
    case.match(full)
    j = np.searchsorted(x["clock"], 9538)
    changed = np.argwhere((x["snowliq"] > 0) != (y["snowliq"] > 0))
    require(changed[0].tolist() == [j, 0] and x["clock"][j] == 9538, "first differing phase")
    loc = replay.meta["local"]
    require(x["snowliq"][j, 0] == loc["top_liquid"] and y["snowliq"][j, 0] == 0, "first layer")
    a, b = split(w, "base"), split(w, "altered")
    effect = findings.bits(a, b)
    base = split(a, "trace")
    index = np.searchsorted(x["clock"], w["clock"])
    zero = findings.bits(base, {k: x[k][index] for k in base})
    delta = b["trace.snowgrain"] - a["trace.snowgrain"]
    onsets = clocks.spans(w["clock"], np.any(delta != 0, axis=1))
    require(onsets and onsets[0][0] == 9538, "incorrect intervention")
    require(not replay.meta["zero"]["bits_different"] and replay.meta["ctrl_exact"], "local repeat")
    return dict(
        local=loc,
        effect=effect,
        clock_spans=onsets,
        continuous=zero,
        live_target=case.label,
        full_target=full.label,
        native_delta_top_m=float(y["snowgrain"][j, 0] - x["snowgrain"][j, 0]),
        explain_gap_m=float(y["snowgrain"][j, 0] - loc["dry"][0]),
        liquid_peak_m=compare.peak(y["snowliq"] - x["snowliq"]),
        refreeze_peak_mm=compare.peak(y["refreeze_by_layer"] - x["refreeze_by_layer"]),
        non_grain=sorted(effect["differences"].keys() - {"trace.snowgrain"}),
        changed_at_end=bool(delta[-1].any()),
        exact_zero=not zero["differences"],
        release=False,
    )


def ice(window, grid):
    """Actual water-equivalent mass is integral(MC-MCL), not the stored diagnostic fraction."""
    k = window["clock"]
    mc = window["mc"] if "mc" in window else window["moisture"]
    gap = mc - window["liquid"]
    mass = gap @ (grid.dlh * 1000)
    nodes = (gap > 0).sum(1)
    require(gap.shape == (len(k), 11) and (gap >= 0).all(), "negative ice")
    info = {}
    for start, end in clocks.spans(k, nodes > 0):
        sl = (k >= start) & (k <= end)
        j = np.flatnonzero(sl)[np.argmax(mass[sl])]
        info[start] = dict(
            end=end,
            hours=0.5 * (end - start + 1),
            peak_mm=float(mass[j]),
            peak_step=int(k[j]),
            nodes=(np.flatnonzero((gap[sl] > 0).any(0)) + 1).tolist(),
            deepest_m=float(grid.znh[np.flatnonzero((gap[sl] > 0).any(0))[-1]]),
            max_water_fraction=float(window["frozen"][sl].max()),
        )
    edges = []
    for j in np.flatnonzero(k % 17520 == 0):
        t = k[j]
        joint = np.flatnonzero((gap[j] > 0) & (window["frozen"][j] > 0))
        record = dict(
            source_step=int(t),
            mass_mm=float(mass[j]),
            joint=bool(len(joint)),
            joint_nodes=(joint + 1).tolist(),
            present=bool(nodes[j] > 0),
            active_nodes=int(nodes[j]),
            thermal_band=bool(((window["temperature"][j] >= 272.15) & (window["temperature"][j] <= 274.15)).any()),
        )
        if j + 1 < len(k):
            for key, field in ((mc, "previous_mc"), (window["liquid"], "previous_liquid"), (window["us"], "us_in")):
                require(not clocks.changed(key[j : j + 1], window[field][j + 1 : j + 2])[0], "handoff failed " + field)
            before = window["previous_mc"][j + 1] - window["previous_liquid"][j + 1]
            record.update(carried_mm=float(before @ (grid.dlh * 1000)), following_exit_mm=float(mass[j + 1]))
        edges.append(record)
    return dict(
        positive=info,
        boundaries=edges,
        peak_mass_mm=float(mass.max()),
        unpaired_ice_mask=int(np.count_nonzero((window["frozen"] > 0) != (gap > 0))),
        zero_lower_band=int(np.count_nonzero((window["temperature"] <= 272.15).any(1))),
    )


def retained_liquid(x, njsc):
    """Reconstruct HYDROL 6316–6328 before the dummy solve, using saved diagnostics.

    This is an offline test of which ice fraction writes the next step's MCL.
    The refreshed fraction (6884–6897) is usable for the temporary evaporation
    solve only. HYDROL 7165–7174 restores the earlier liquid state.
    """
    require(1 <= njsc <= len(USDA_MCR), "texture")
    residual = USDA_MCR[njsc - 1]
    k = x["clock"]
    mc, observed = x["mc"], x["liquid"]

    def score(fraction):
        predicted = np.minimum(mc, residual + (1.0 - fraction) * (mc - residual))
        mismatch = np.any((mc > predicted) != (mc > observed), axis=1)
        return dict(**compare.compare(observed, predicted, k), wrong_liquid_steps=clocks.spans(k, mismatch))

    measured = score(x["entering"])
    return dict(
        mcr=residual,
        carried=measured,
        if_refreshed=score(x["frozen"]),
        ok=not measured["over"] and not measured["wrong_liquid_steps"],
    )


def continuity(cross, repeat, full_cross, full_repeat):
    """Separate December identity, January interpolation and integrated weather effects."""
    a, b = cross.meta["input"], repeat.meta["input"]
    require(
        a["name"] == "cross"
        and b["name"] == "repeat"
        and a["weather"][0] == b["weather"][0]
        and b["january_raw"] == a["weather"][1]["raw"]
        and b["parameters"] == a["parameters"]
        and a["deck"] == b["deck"]
        and a["initial"] == b["initial"]
        and a["arjv"] == b["arjv"],
        "December or January identity",
    )
    cross.match(full_cross)
    repeat.match(full_repeat)
    x, y = cross.read("window"), repeat.read("window")
    np.testing.assert_array_equal(x["clock"], y["clock"])
    k = x["clock"]
    jan = np.searchsorted(k, 17521)
    mask = k <= 17520
    common = {key: v[mask] for key, v in x.items()}
    early = dict(
        compact_window=findings.bits(common, {key: y[key][mask] for key in common}),
        compact_end=findings.bits(cross.read("years"), repeat.read("years")),
        native_window=findings.bits(full_cross.read("steps-1961"), full_repeat.read("steps-1961")),
        native_end=full_cross.meta["1961"]["plain"]["digests"] == full_repeat.meta["1961"]["plain"]["digests"],
    )
    later = {}
    inputs = "temp_air rain precip_snow qair swdown".split()
    changed = np.logical_or.reduce([x[key] != y[key] for key in inputs])
    later["clock_inputs"] = clocks.spans(k, changed)
    for name, case, full, w in (("cross", cross, full_cross, x), ("repeat", repeat, full_repeat, y)):
        temp = w["temp_air"]
        ref = join([full.read("steps-1961"), full.read("steps-1962")])
        later[name] = dict(
            T_before=float(temp[jan - 1]),
            T_after=float(temp[jan]),
            jump_K=float(temp[jan] - temp[jan - 1]),
            annual=clocks.at(w, 17520),
            next_step=clocks.at(w, 17521),
            physical=ice(w, case.grid),
            reference=ice(ref, case.grid),
        )
    change = {}
    for name, left, right in (("compact", cross, repeat), ("full", full_cross, full_repeat)):
        z = right.read("daily")["days"] - left.read("daily")["days"]
        q = dict(early_peak=compare.peak(z[:365]))
        for day in (1, 3, 30, 56):
            sl = (k > 17520) & (k <= 17520 + 48 * day)
            row = q[str(day)] = dict(
                agb_bgb=z[364 + day, 2:4].tolist(), integrated_gpp_npp=z[365 : 365 + day, :2].sum(0).tolist()
            )
            if name == "compact" and sl.sum() == 48 * day:
                row.update(
                    uptake_mm=float((y["rootsink"][sl] - x["rootsink"][sl]).sum()),
                    supply_gap=float((y["exit_humrel"][sl] - x["exit_humrel"][sl])[-1]),
                )
        change[name] = q
    return dict(december=early, january=later, climate=change, release=False)
