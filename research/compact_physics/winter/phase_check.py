"""Offline source checks on measured PFT14 winter records. No time evolution.

Apply the scalar relationships in the Fortran source to already saved
operands. Neither a solver nor a route for constructing a restart.
Full JAX did not save all internal terms. Score only observed quantities.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from jax_orchidee.sechiba import hydrol

from ..global_validation.domain_readback import Records, require
from . import compare, layer_check, review
from .records import WINTER, digest

# constantes_soil_var.f90:250–268, mineral USDA rows exercised here only.
PROPERTIES = {3: (1.89, 0.0075, 0.065, 0.41), 5: (1.37, 0.0016, 0.034, 0.46)}
LOW, HIGH = 272.15, 274.15
LHF = 333600.0
# Key observations, including several explicitly dry controls.
WATCH = {
    "natural": (18482, 18483, 18528, 18535, 18536),
    "cross": (17519, 17520, 17521, 17522, 17523, 17528),
    "repeat": (17520, 17521, 17525, 17527, 17528),
    "plus": (525600, 525601, 525605, 525606),
    "neighbor": (18483, 18534, 18535, 18536),
    "snow319": (9499, 9529, 9538, 9553, 9554),
    "snow329": (6073, 6090),
    "warm": (17520, 17521),
}


def inlet_temperature(previous, znh, znt):
    """thermosoil_diaglev 3503–3511 and hydrol_calculate_temp_hydro 9615–9660.

    The PFT14 weight is 1 and explicit snow is above the column. Build
    overlaps in source order, independently of JAX's vectorized scan.
    """
    require(previous.shape[1:] == (1, 32, 2) and znh.shape == (11,) and znt.shape == (32,), "paper grid")
    require(znh[0] == 0 and (np.diff(znh) > 0).all() and (np.diff(znt) > 0).all(), "inverted grid")
    temp = np.zeros((len(previous), 11))
    diag = znt[:11]
    left = 0.0
    for j in range(11):
        right = znh[-1] if j == 10 else (znh[j] + znh[j + 1]) / 2.0
        if right > diag[-1] and left < diag[-1] - 1e-8:
            right = diag[-1]
        require(right > left, "empty overlap")
        if right > diag[-1] and left >= diag[-1] - 1e-8:
            temp[:, j] = previous[:, 0, 10, 1]
        else:
            top = 0.0
            for level, bottom in enumerate(diag):
                overlap = max(0.0, min(right, bottom) - max(left, top))
                temp[:, j] += previous[:, 0, level, 1] * (overlap / (right - left))
                top = bottom
        left = right
    return temp


def corrected(temp, water, dh, texture):
    """hydrol_soil_froz 8397–8456. Both depth means have their own denominator."""
    require(texture in PROPERTIES and temp.shape == water.shape and water.shape[1:] == (11,), "scope")
    require(
        dh.shape == (11,)
        and np.all(dh > 0)
        and np.isfinite(temp).all()
        and (water > 0).all()
        and np.isfinite(water).all(),
        "operands",
    )
    n, a, r, s = PROPERTIES[texture]
    require(
        (n, a, r, s)
        == tuple(v[texture - 1] for v in [hydrol.USDA_NVAN, hydrol.USDA_AVAN, hydrol.USDA_MCR, hydrol.USDA_MCS]),
        "texture constants",
    )
    within = (temp >= LOW) & (temp < HIGH)
    linear = within & (water < r + 1.0e-8)
    thermo = within & ~linear
    fraction = np.ones_like(temp)
    fraction[temp < LOW] = 0.0
    fraction[linear] = (temp[linear] - LOW) / 2.0
    potential = 2.2 * 1000.0 * a * (HIGH - temp[thermo]) * LHF / 273.15 / 10.0
    maximum = (s - r) * (1 + potential**n) ** (1 / n - 1)
    fraction[thermo] = np.minimum(maximum / (water[thermo] - r), 1)
    raw = 1 - fraction
    depth = (raw * dh).sum(1) / dh.sum()
    saturation = (water[:, :10] / s * dh[:10]).sum(1) / dh[:10].sum()
    return np.minimum(1.0, raw * (depth * saturation**2)[:, None]), raw, depth, saturation, linear


def heat(ptn, long_wet):
    """thermosoil_getdiff 2719–2763. The two endpoint equalities affect latent storage."""
    require(ptn.shape == long_wet.shape and ptn.shape[1:] == (32,), "thermal profile")
    in_band = (ptn >= LOW) & (ptn <= HIGH)
    latent = np.where(in_band, long_wet * LHF * 1000.0 / 2.0, 0.0)
    latent[:, 11:] = 0.0
    return 1 - np.clip((ptn - LOW) / 2.0, 0.0, 1.0), latent


def audit(x, grid, texture, clocks):
    k = x["clock"]
    require(np.all(np.diff(k) == 1) and np.isin(clocks, k).all(), "clock range")
    mc = x["mc"] if "mc" in x else x["moisture"]
    dh = grid.dlh * 1000.0
    r = PROPERTIES[texture][2]
    temp = inlet_temperature(x["previous_ptn"], grid.znh, grid.znt)
    entering, raw, depth, saturation, lin = corrected(temp, x["previous_mc"], dh, texture)
    refreshed, *_ = corrected(temp, mc, dh, texture)

    # Retained liquid is restored after the temporary evaporation solve.
    def read(proportion):
        return np.minimum(mc, r + (1.0 - proportion) * (mc - r))

    liquid = read(entering)
    ice, latent = heat(x["temperature"], x["wet_long"][:, 0, :, 1])
    estimates = dict(temp_hydro=temp, entering=entering, frozen=refreshed, liquid=liquid, thermal_ice=ice, supp=latent)
    scores = {key: compare.compare(x[key], v, k) for key, v in estimates.items() if key in x}
    require({"liquid", "frozen"} <= scores.keys(), "missing frozen water or liquid")
    status = {
        key: int(((x[key] > 0) != (estimates[key] > 0)).sum())
        for key in ("frozen", "entering", "thermal_ice", "supp")
        if key in x
    }
    status["liquid_gap"] = int(((mc > liquid) != (mc > x["liquid"])).sum())
    after = (mc - x["liquid"]) @ dh
    wrong = (mc - read(refreshed)) @ dh
    # Negative controls substitute a different read only. These numbers
    # do not predict a change after any subsequent integration.
    wrong_next = corrected(
        inlet_temperature(np.stack((x["bare_temperature"], x["temperature"]), axis=2)[:, None], grid.znh, grid.znt),
        x["previous_mc"],
        dh,
        texture,
    )[0]
    late = (mc - read(wrong_next)) @ dh
    details = []
    for clock in clocks:
        i = int(np.searchsorted(k, clock))
        details.append(
            dict(
                k=int(k[i]),
                surface_node_old_K=x["previous_ptn"][i, 0, 0, 1],
                surface_node_new_K=x["temperature"][i, 0],
                thermal_fraction=ice[i, 0],
                thermal_supp_J_m3_K=latent[i, 0],
                hydro_K=temp[i, 0],
                mc_in=x["previous_mc"][i, 0],
                above_residual=mc[i, 0] - r,
                before_correction=raw[i, 0],
                depth_mean=depth[i],
                saturation_mean=saturation[i],
                corrected_entry=entering[i, 0],
                corrected_auxiliary=x["frozen"][i, 0],
                measured_ice_mm=after[i],
                if_auxiliary_mm=wrong[i],
                if_new_temperature_mm=late[i],
            )
        )
    return dict(
        first=int(k[0]),
        last=int(k[-1]),
        intervals=len(k),
        linear_node_steps=int(lin.sum()),
        scores=scores,
        missing=sorted(estimates.keys() - scores.keys()),
        flags=status,
        peak_after_mm=float(after.max()),
        if_use_auxiliary_mm=compare.peak(wrong - after),
        if_use_new_ptn_mm=compare.peak(late - after),
        if_use_auxiliary_presence_errors=int(((after > 0) != (wrong > 0)).sum()),
        if_use_new_ptn_presence_errors=int(((after > 0) != (late > 0)).sum()),
        observed_ok=not any(status.values()) and not any(v["over"] for v in scores.values()),
    ), details


def collect(archive):
    raw = Path(__file__).with_name("RECORDS.json").read_bytes()
    require(digest(raw) == layer_check.INDEX, "pin")
    m = json.loads(raw)
    ids = [v[k] for v in m["arms"].values() for k in ("case", "full") if k in v]
    sims = review.load(archive, dict(m, runs={k: m["runs"][k] for k in ids}))
    values, detail = {}, []
    for label, roles in m["arms"].items():
        for key in ("case", "full"):
            if key not in roles:
                continue
            obj = sims[roles[key]]
            sims[roles["case"]].match(obj)
            opts = obj.meta["input"]
            f = opts["flags"]
            require(
                all(
                    f[t]
                    for t in (
                        "OK_EXPLICITSNOW",
                        "OK_FREEZE",
                        "OK_FREEZE_CWRR",
                        "OK_THERMODYNAMICAL_FREEZING",
                        "OK_FREEZE_THERMIX",
                    )
                )
                and not f["use_refSOC_hydrol"]
                and f["FR_DT"] == 2.0
                and f["SMTOT_CORR"] == 2.0
                and f["FROZ_FRAC_CORR"] == f["MAX_FROZ_HYDRO"] == 1.0,
                "configuration",
            )
            report, rows = audit(layer_check.read(obj), obj.grid, opts["njsc"], WATCH[label])
            if key == "case":
                require(not report["missing"], "incomplete Compact capture")
            values[obj.label] = report
            detail.extend(
                dict(site=obj.site, arm=label, engine="Compact" if key == "case" else "Full", **entry) for entry in rows
            )
    return dict(
        records=values,
        index=layer_check.INDEX,
        pins=archive.pins,
        note="Offline source identities only. No new Fortran integration. Full JAX has no observation for terms listed as missing. Node 1 except means (11 levels for frozen depth and 10 for saturation) and integrated water equivalents. Negative controls keep observed post-solve MC.",
        release=False,
        training=False,
        assimilation=False,
    ), detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact_outputs", type=Path)
    parser.add_argument("--write")
    args = parser.parse_args()
    store = Records(args.compact_outputs.resolve(strict=True))
    report, rows = collect(store)
    raw = review.encode(report)
    if args.write:
        require(re.fullmatch("phase-[0-9]{2}", args.write), "output name")
        target = store.folder / WINTER / args.write
        require(target.resolve() == target and target.parent.is_dir(), "output path")
        target.mkdir()
        with (target / "report.json").open("xb") as f:
            f.write(raw)
        with (target / "steps.tsv").open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(
        "SHA256",
        digest(raw),
        "series",
        len(report["records"]),
        "observed failures",
        [k for k, v in report["records"].items() if not v["observed_ok"]],
        "release=False",
    )


if __name__ == "__main__":
    main()
