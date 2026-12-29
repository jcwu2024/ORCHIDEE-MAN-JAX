"""Offline checks at the four recorded within-day snow restarts.

Test the temperature references and the use of new snow cover. No time
advance, state replacement, or inference of an unobserved column budget.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from ..global_validation.domain_readback import Records, require
from . import clocks, compare, review
from .layer_check import INDEX
from .records import WINTER, digest


def references(x):
    """ENERBIL and THERMOSOIL use different previous temperatures after a clamp."""
    storage = (x["surfheat_incr"] + x["coldcont_incr"]) / 1800.0
    exchange = x["netrad"] - x["latent_flux"] - x["sensible"] + x["soilflx_in"]
    gross = exchange - storage
    identity = x["soilcap_in"] * (x["skin_begin"] - x["skin_in"]) / 1800.0
    k = x["clock"]
    require(np.all(np.diff(k) == 1), "interval gap")
    require(
        np.array_equal(x["skin_energy"][:-1], x["skin_begin"][1:])
        and np.array_equal(x["surface"][:-1], x["skin_in"][1:]),
        "missing thermal state",
    )
    return identity, dict(
        affected=clocks.spans(k, identity != 0),
        peak_at=int(k[np.argmax(abs(identity))]),
        apparent_gap_W_m2=compare.peak(gross),
        reference_term_W_m2=compare.peak(identity),
        unexplained_W_m2=compare.peak(gross - identity),
        total_enthalpy_qualified=False,
    )


def soil_profile(c, d, top_c, top_d, boundary):
    """thermosoil_profile 1804–1834. Use the just-written snow and incoming coefficients."""
    require(c.shape == d.shape == (31, 2), "two slots")
    result = np.empty((32, 2))
    result[0] = top_c + top_d * boundary
    for j in range(31):
        result[j + 1] = c[j] + d[j] * result[j]
    return result


def warm_snow(x, i, c, d, lam):
    """Only the two retained thin packs with no drainage, refreezing or excess.

    explicitsnow_profile 1682–1690, melt_refrz 1443–1486 and main 274–306.
    Check melt energy against mass before the observed top-only sublimation.
    Ice is not exhausted. This is internal melt, not water delivered to soil.
    """
    require(
        x["maxmass"][i] == x["melt_heat"][i] == x["melt"][i] == x["temp_sol_add_exit"][i] == 0
        and not any(x[key][i].any() for key in ("refreeze_by_layer", "percolation", "excess"))
        and (x["snowtemp"][i] == 273.15).all()
        and x["vevapsno"][i] >= 0
        and (x["snowdz"][i] > 0).all(),
        "unobserved transfer",
    )
    mass = x["density"][i] * x["snowdz"][i]
    require((mass > x["snowliq"][i] * 1000).all(), "ice exhausted")
    mass[0] += x["vevapsno"][i]

    def predict(add):
        t = np.empty(3)
        t[0] = (lam * c[0] + (x["skin_energy"][i] + add)) / (1 + lam * (1 - d[0]))
        for q in (0, 1):
            t[q + 1] = c[q] + d[q] * t[q]
        return t, mass * 2106.0 * np.maximum(0, t - 273.15)

    temp, q = predict(x["temp_sol_add"][i])
    _, without = predict(0)
    measured = x["melt_by_layer"][i] * (2.8345e6 - 2.5008e6)
    require((temp > 273.15).all() and (measured > 0).all(), "not melting")
    return dict(
        snow_temperature_before_phase_K=temp.tolist(),
        internal_melt_J_m2=measured.tolist(),
        max_heat_gap_W_m2=compare.peak(q - measured) / 1800.0,
        if_skip_energy_correction_W_m2=compare.peak(without - measured) / 1800.0,
    )


def at_cut(sim, series, reference, cut):
    t = cut["clock"]
    i = int(np.searchsorted(series["clock"], t)) + 1
    z = sim.read("snow-" + str(t))
    require(
        int(z["state.column.clock"]) == t
        and series["clock"][i] == t + 1
        and reference["clock"][i] == t + 1
        and not cut["continuous"]["bits_different"],
        "restart timing",
    )
    th = "state.column.fast.thermal."
    c, d, lam = (z[th + key][0] for key in ("cgrnd_snow", "dgrnd_snow", "lambda_snow"))
    x = series
    for key, name in [
        ("state.column.fast.ground_temperature", "skin_in"),
        (th + "temp_sol_beg", "skin_begin"),
        (th + "soilcap", "soilcap_in"),
        (th + "soilflx", "soilflx_in"),
        ("state.pack.snowdz", "previous_snowdz"),
    ]:
        np.testing.assert_array_equal(z[key].reshape(-1), x[name][i].reshape(-1))
    solved = x["skin_energy"][i]
    cover = x["cover"][i]
    bottom = x["snowtemp"][i, -1]

    def observed(rows):
        return np.stack([rows["bare_temperature"][i], rows["temperature"][i]], axis=1)

    def prediction(temp, f):
        return soil_profile(z[th + "cgrnd"][0], z[th + "dgrnd"][0], c[-1], d[-1], f * bottom + (1.0 - f) * temp)

    measured = observed(x)
    current = prediction(solved, cover)
    return dict(
        restart=t,
        read=t + 1,
        air_K=x["temp_air"][i],
        solved_K=solved,
        skin_K=x["surface"][i],
        snow_bottom_K=bottom,
        old_cover=x["cover_in"][i],
        new_cover=cover,
        values=current.size,
        correct_K=compare.peak(measured - current),
        compact_vs_independent_full_K=compare.peak(measured - observed(reference)),
        if_use_previous_cover_K=compare.peak(measured - prediction(solved, x["cover_in"][i])),
        if_use_capped_grid_K=compare.peak(measured - prediction(x["surface"][i], cover)),
        if_omit_cover_K=compare.peak(measured - prediction(solved, 0.0)),
        melting=warm_snow(x, i, c, d, lam) if cover > 0 else None,
    )


def audit(store):
    raw = Path(__file__).with_name("RECORDS.json").read_bytes()
    require(digest(raw) == INDEX, "wrong receipts")
    m = json.loads(raw)
    names = ("snow319", "snow329")
    labels = [m["arms"][name][role] for name in names for role in ("case", "full")]
    runs = review.load(store, dict(m, runs={k: m["runs"][k] for k in labels}))
    results = {}
    for arm in names:
        sim, ref = (runs[m["arms"][arm][role]] for role in ("case", "full"))
        sim.match(ref)
        x, y = sim.read("window"), ref.read("window")
        np.testing.assert_array_equal(x["clock"], y["clock"])
        a, b = references(x)
        c, d = references(y)
        cuts = [at_cut(sim, x, y, r) for r in sim.meta["in_snow"]]
        require(len(cuts) == 2 and [p["melting"] is not None for p in cuts] == [True, False], "snow scope")
        results[arm] = dict(
            site=sim.site,
            cuts=cuts,
            compact=b,
            full=d,
            temperature_reference_difference_W_m2=compare.peak(a - c),
            local_checks=b["unexplained_W_m2"] < 1e-7
            and d["unexplained_W_m2"] < 1e-7
            and cuts[0]["melting"]["max_heat_gap_W_m2"] < 1e-7
            and max(z["correct_K"] for z in cuts) <= 1e-8,
        )
    return dict(
        index=INDEX,
        cases=results,
        pins=store.pins,
        scope="Two Compact cuts per snow window. Independent full trajectories have no matching coefficient dump.",
        release=False,
        training=False,
        total_enthalpy_qualified=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact_outputs", type=Path)
    parser.add_argument("--write")
    args = parser.parse_args()
    store = Records(args.compact_outputs.resolve(strict=True))
    data = audit(store)
    raw = review.encode(data)
    if args.write:
        require(re.fullmatch("thermal-[0-9]{2}", args.write), "name")
        target = store.folder / WINTER / args.write
        require(target.resolve() == target and target.parent.is_dir(), "archive")
        target.mkdir()
        with (target / "report.json").open("xb") as f:
            f.write(raw)
    print("SHA256", digest(raw), {k: v["local_checks"] for k, v in data["cases"].items()}, "release=False")


if __name__ == "__main__":
    main()
