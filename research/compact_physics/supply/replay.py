"""Small, pinned training windows. No JAX model invocation and no synthetic teacher."""

import io
import json

import numpy as np

from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment
from ..atlas import source
from ..readiness import raw
from . import protocol, sample, water

JAN = {
    "141.0-075.0": (
        "6733b9478b34ba9e7e9f6f7c439fbaeccf611f01e9f88f4722b9d67df45ab551",
        "70bd318dfe0908d2b5ec18e82a9bd0f566d7546b02340f956b695a1daccbe430",
    ),
    "249.0-113.0": (
        "8f689372823442bae4dfb16e626128cbd07550d7981714b8646e2ebc9641c85a",
        "50ae21348c85eed71b89ba169bb20d4b9bfe6365f0b38b1d9d36b29f45080a22",
    ),
}
DRY = {
    "dry-247.0-113.0-04": "4b94acd757c9a09ef33861f5a3203b196938b0781325a5b4f326bd271fe9b798",
    "dry-273.0-101.0-01": "68a65ec7532838e5e12b2eebd146e1dd81196fd1a81f443e29aa0e4e91e31e03",
    "dry-273.0-101.0-03": "ba2415ce05c154f7fc48d821914ff5ef12d98fb306bd4e3415d59fc7839a82fa",
}
obs_columns = ("GPP_model", "NPP_model", "AGB_model", "BGB_model", "MAINT_RESP", "GROWTH_RESP")


def full_window(root, code):
    def checked(f):
        return sample.reviewed(root, "interface/probe/" + f)

    def read(name):
        with np.load(io.BytesIO(checked(name)), allow_pickle=False) as f:
            return dict(f)

    v = json.loads(checked("verified.json"))
    verify(
        v["station"] == "141.0-075.0"
        and v["zero_change"]
        and v["physics"] == source.PHYSICS
        and all(v["signatures"].values()),
        "unauthenticated main pilot",
    )
    for key in ("daily.npz", "block-end.npz"):
        a, b = (read(k + "-01/" + key) for k in ("plain", "record"))
        verify(a.keys() == b.keys() and all(water.same(a[k], b[k]) for k in a), "observed trajectory changed")
    days = read("record-01/daily.npz")
    r = json.loads(checked("record-01/receipt.json"))
    verify(
        r["driver"]["head"] == sample.MAIN_SHA
        and r["driver"]["site"] == v["station"]
        and r["driver"]["tested_interval"] == [17521, 18912],
        "wrong clock",
    )
    u, w = (read(f"record-01/{k}-raw.npz") for k in ("day1", "block"))
    verify(u.keys() == w.keys() and len(u) == 49, "diagnostic columns")
    x = {k: np.concatenate((u[k], w[k])) for k in u}
    np.testing.assert_array_equal(x["clock"], np.arange(17521, 18913))
    for k in ("humrel", "qsurf"):
        np.testing.assert_array_equal(x[k][1:], x["exit_" + k][:-1])
    np.testing.assert_array_equal(x["us_in"][1:], x["us"][:-1])
    np.testing.assert_array_equal(x["roots_in"][1:], x["roots"][:-1])
    np.testing.assert_array_equal(x["transpir"], x["hydrol_transpir"])
    verify(
        not any(x[k].any() for k in ("snow", "flood", "others"))
        and np.all(x["threshold"] == water.EPS)
        and np.all(x["preferred"] == 4),
        "not single PFT14",
    )
    area = x["area0"] * x["vegtot"]
    actual = x["transpir"]
    metrics = water.partition(
        actual, x["rootsink"], x["us_in"], x["hum_in"], area, roots=x["roots_in"], outgoing=x["us"]
    )
    metrics.update(
        before_after=water.factors(actual, x["transpot"], x["vbeta3"], x["vbeta3pot"], x["clock"]),
        evaporation=water.peak(x["vevapp"] - x["snow"] - x["bare"] - x["flood"] - x["wet"] - actual),
        energy=water.peak(
            x["netrad"]
            - x["fluxsens"]
            - x["fluxlat"]
            + x["soilflx_in"]
            - x["soilcap_in"] * (x["temp_sol"] - x["temp_in"]) / 1800
        ),
        tr_ns=water.peak(x["tr_ns"] - x["rootsink"].sum(1)),
        grid_hydrol_in=water.peak(x["humrel"] - x["hum_in"]),
        area_nonunit=int(np.sum(area != 1)),
    )
    verify(metrics["evaporation"] < 1e-8 and metrics["energy"] < 1e-7 and metrics["tr_ns"] < 1e-12, "flux closure")
    targets = {"obs": np.column_stack([days[k] for k in obs_columns])}
    for k in (*origin.DAWN, "inundation"):
        a = x[k].reshape(29, 48)
        verify(np.all(a == a[:, :1]), "changed within day")
        targets[k] = a[:, 0]
    for k in ("humrel", "qsurf", "growth", "shumdiag", "stempdiag"):
        targets[k] = x[k].reshape(29, 48, *x[k].shape[1:])
    for k in ("humrel", "qsurf"):
        targets["next_" + k] = x["exit_" + k][47::48]
    for k in ("roots", "moisture"):
        targets[k] = x[k][47::48]
    code["validate_block"](targets, 29, {k: x[k][0] for k in ("humrel", "qsurf")})
    metrics.update(
        targets=sum(z.size for z in targets.values()),
        negative_half_hours=int(np.sum(x["gpp"] < 0)),
        signed_sum_error=water.peak(x["gpp"].reshape(29, 48).sum(1) - targets["obs"][:, 0]),
        supplementary=water.round_trip(
            dict(
                transpot=x["transpot"].reshape(29, 48),
                rootsink=x["rootsink"].reshape(29, 48, 11),
                area=area.reshape(29, 48),
            )
        ),
        reference=v["receipts"],
        control=v["signatures"],
        restart=v["restart_test"],
        plain_timing=v["plain_timing"],
        observed_timing=v["observed_timing"],
    )
    return x, targets, metrics, r["driver"]


def january(root, s, code, full):
    token, main = JAN[s]
    home = root / source.OUT / f"station-{s}-01/physical"
    prior = root / source.OUT.parent / "20261226-freeze-labels" / f"phase-trace-{s[:3]}-01"
    r = store.sealed(home, main)[0]
    trace = store.sealed(prior, token)[0]
    verify(
        r["site"] == trace["site"] == s
        and r["identity"] == trace["identity"]
        and not r["control"]["bits_different"]
        and trace["observations_neutral"]
        and trace["first_clock"] == 17521
        and trace["last_clock"] == 18912,
        "different January origins",
    )
    x = pkg.read_npz(prior / "phase.npz", trace["phase"]["steps"])
    files = r["runs"]["labels"]["files"]
    old = pkg.read_npz(home / "labels/1961.npz", files["1961"])
    f = home / "labels/labels-1965.npz"
    verify(sha(f.read_bytes()) == files["labels-1965"], "wrong mother block")
    with np.load(f, allow_pickle=False) as z:
        labels = {k: z[k][365:394].copy() for k in z}
    verify(len(labels) == 54 and not (labels["obs"][:, 0] < 0).any(), "window schema or signed daily mismatch")
    np.testing.assert_array_equal(labels["clock"], 17520 + 48 * np.arange(1, 30))
    raw.validate(code, labels, 29, {k: old["column.fast." + k] for k in ("humrel", "qsurf")})
    # The earlier trace predates signed carbon. Its inlet MUST come from its own run,
    # even when both runs have the same deck and one station matches bit for bit.
    from ..heat_audit import BASELINES

    before = prior.parent / f"long-{s[:3]}-01"
    history = store.sealed(before, BASELINES[s][0])[0]
    verify(history["identity"] == trace["identity"] and not history["control"]["bits_different"], "prior origin")
    previous = pkg.read_npz(before / "plain/1961.npz", history["runs"]["plain"]["files"]["1961"])
    differences = {}
    for k in (*origin.HALF_HOUR, *origin.PROFILES, "us", "roots"):
        a = x[k][:, -1] if k in ("us", "roots") else x[k]
        differences[k] = dict(
            bits_same=water.same(a, labels[k]),
            changed=int(np.sum(a != labels[k])),
            max_abs=water.peak(a.astype(float) - labels[k].astype(float)),
        )
    us = x["us"].reshape(-1, 11)
    prior_us = np.vstack((previous["column.fast.soil.soil.us"], us[:-1]))
    h = x["humrel"].ravel()
    a = x["transpir"].ravel()
    result = dict(
        older_trace=token,
        older_commit=trace["commit"],
        physical=main,
        physical_commit=r["commit"],
        us_entry_error=water.peak(prior_us.sum(1) - h),
        prior_vs_current=differences,
        previous=BASELINES[s][0],
        current_total_mm=float(labels["transpir"].sum()),
        positives=int(np.sum(a > 0)),
        disabled=int(np.sum(h <= 1e-8)),
        transpir_mm=float(a.sum()),
        hydro_ice=int(np.sum((x["frozen"] > 0).any(-1))),
        thermal=int(np.sum((x["thermal_ice"] > 0).any(-1))),
        potential_observed=False,
        sink_observed=False,
    )
    if s == "141.0-075.0":
        verify(all(item["bits_same"] for item in differences.values()), "January trace drift at 141")
        native, targets, _, driver = full
        folder = root / source.HOME.parent / "expand_837c9fb5/sites" / s / "native-01"
        native_report = store.sealed(folder, r["reference"])[0]
        early = source.checked(folder / "1961/year.json", native_report["years"]["1961"])
        later = source.checked(folder / "1962/year.json", native_report["years"]["1962"])
        verify(
            driver["inputs"] == r["inputs"]
            and driver["annual_id"] == native_report["years"]["1962"]
            and driver["predecessor"] == early["final"]
            and driver["weather"] == later["forcing_sha256"]
            and driver["parameters"] == later["before"] == later["after"]
            and driver["original_deck"] == early["deck_sha256"] == later["deck_sha256"],
            "unmatched native record",
        )
        result["targets"] = {k: water.peak(labels[k] - v) for k, v in targets.items()}
        result["auxiliary"] = {k: water.peak(x[k].ravel().astype(float) - native[k].astype(float)) for k in raw.EXTRA}
        q = water.allocation(a, prior_us, prior_us.sum(1), np.ones_like(a))
        result["derived_sink_vs_native"] = water.peak(q - native["rootsink"])
        result["derived_identity_only"] = water.peak(q.sum(1) - a)
    return result


def dry(db, tag, pin):
    home = db.root / source.OUT / tag
    r = store.sealed(home, pin)[0]
    s = r["site"]
    verify(
        s in db.train
        and s in ("247.0-113.0", "273.0-101.0")
        and r["diagnostic"]
        and not r["usable_for_restart"]
        and not r["daily"]["bits_different"]
        and not r["half"]["bits_different"],
        "dry control",
    )
    name, ref = r["native"]
    other = home.parent / name
    trace = store.sealed(other, ref)[0]
    verify(
        trace["site"] == s
        and trace["identity"] == r["identity"]
        and not trace["control"]["bits_different"]
        and not trace["delta"]["bits_different"],
        "native observer",
    )
    verify(
        not experiment.git(
            "diff",
            "--name-only",
            r["commit"],
            protocol.registry.RC,
            "--",
            "jax_orchidee",
            protocol.registry.BASE,
            "research/compact_physics/phase_scan.py",
            "research/compact_physics/transition.py",
        ),
        "different uptake implementation",
    )
    case = source.Input(db, s)
    verify(case.identity == r["identity"], "wrong water properties")
    np.testing.assert_array_equal(case.start["site"].heat.veget_max, [[0.0, 1.0]])
    config = case.start["site"].water
    w = (config.dz + np.r_[config.dz[1:], 0.0]) / 2.0
    # transition.solve uses water_ledger.weights(dz), not the separate hydraulic dh table.
    dh_gap = water.peak(w - config.dh)
    records = {}
    a = pkg.read_npz(home / "unified.npz", r["trace"])
    b = pkg.read_npz(other / "trace.npz", trace["trace"])
    np.testing.assert_array_equal(a["clock"], b["clock"])
    for model, x in (("compact", a), ("native", b)):
        np.testing.assert_array_equal(np.diff(x["clock"]), 1)
        np.testing.assert_array_equal(x["old_us"][1:], x["us"][:-1])
        np.testing.assert_array_equal(x["humrel"][1:], x["exit_humrel"][:-1])
        verify(not x["frozen"].any() and not x["snow"].any(), "dry trace outside scope")
        h = x["humrel"] if model == "compact" else x["old_supply"]
        result = water.partition(
            x["transpir"],
            x["sink"],
            x["old_us"],
            h,
            np.ones_like(h),
            compact=model == "compact",
            roots=x["old_roots"],
            outgoing=x["us"],
        )
        delta = (x["moisture"] - x["old_mc"]) @ w
        balance = delta - (x["ground"] - x["tile_ae"]) + x["sink"].sum(1) + x["runoff"] + x["bottom"]
        verify(water.peak(balance) < 1e-8, "independent column closure " + model)
        result["soil_mm"] = water.peak(balance)
        result["same_via_entry_humrel"] = water.same(
            x["sink"], water.allocation(x["transpir"], x["old_us"], h, np.ones_like(h))
        )
        records[model] = result
    return dict(
        site=s,
        weight_minus_dh_mm=dh_gap,
        clock=[int(a["clock"][0]), int(a["clock"][-1])],
        identity=case.identity,
        compact_source=pin,
        native_source=ref,
        controls=[
            r["daily"]["bits_different"],
            r["half"]["bits_different"],
            trace["control"]["bits_different"],
            trace["delta"]["bits_different"],
        ],
        measurements=records,
    )


def run(args, r):
    db, _ = protocol.prepare(args, r)
    code = raw.validator()
    full = full_window(args.root, code)
    r.update(main=sample.MAIN_SUMS, main_probe=full[2], january={}, dry={})
    for s in JAN:
        r["january"][s] = january(args.root, s, code, full)
    for name, pin in DRY.items():
        r["dry"][name] = dry(db, name, pin)
    protocol.finish(db)
    print(full[2]["before_after"], [item["clock"] for item in r["dry"].values()])


if __name__ == "__main__":
    experiment.execute(run)
