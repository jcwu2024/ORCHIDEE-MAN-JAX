"""Separate direct canopy effects, water timing and atmospheric feedback on the delivery trajectory."""

import argparse
import json
import time
from pathlib import Path

from .delivery_capture import DAYS, sha, verify
from .paired_cost import pin
from .rain_timing import only_second
from .water_frames import group_mean


def load_pair(control, recorded, site, pct):
    import numpy as np

    paths = [p / site / str(pct) for p in (control, recorded)]
    meta = [json.loads((p / "run.json").read_bytes()) for p in paths]
    daily = []
    for p, m in zip(paths, meta, strict=True):
        raw = (p / "daily.jsonl").read_bytes()
        verify(sha(raw) == m["daily_sha256"], "ledger sha")
        daily.append([json.loads(r) for r in raw.splitlines()])
    for field in (
        "site",
        "year",
        "initial_clock",
        "checkpoint_sha256",
        "forcing_sha256",
        "deck_sha256",
        "parameters",
        "arjv",
        "days",
        "daily_sha256",
    ):
        verify(meta[0][field] == meta[1][field], (site, pct, field))
    verify(daily[0] == daily[1] and len(daily[0]) == DAYS[site], "unchanged state and values")
    data = paths[1] / "frames.npz"
    verify(sha(data.read_bytes()) == meta[1]["frames_sha256"], "frames sha")
    with np.load(data, allow_pickle=False) as z:
        f = dict(z)
    n = DAYS[site]
    np.testing.assert_array_equal(f["istp"].ravel(), meta[0]["initial_clock"] + np.arange(1, 48 * n + 1))
    np.testing.assert_allclose(f["humrel"].ravel()[1:], f["end_humrel"].ravel()[:-1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(f["arjv"], meta[0]["arjv"], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(f["veget_max"], 1.0)
    np.testing.assert_allclose(f["roots"].sum(-1), 1.0, atol=1e-12, rtol=0)
    ledger = {k: np.array([r[k] for r in daily[0]]) for k in daily[0][0] if k != "state_sha256"}
    c = ledger
    carbon = c["biomass"] - c["previous_carbon"] - c["NPP"] - c["co2_to_bm"] + c["bm_to_litter"] + c["turnover_daily"]
    respiration = c["GPP"] - c["NPP"] - c["resp_maint"] - c["resp_growth"]
    np.testing.assert_allclose(carbon, 0.0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(respiration, 0.0, atol=1e-9, rtol=0)
    return (
        f,
        ledger,
        dict(
            control=meta[0],
            recorded=meta[1],
            carbon=float(abs(carbon).max()),
            respiration=float(abs(respiration).max()),
        ),
    )


def variants(base, target):
    import numpy as np

    for key in (
        "t2m",
        "pb",
        "ca",
        "temp_growth",
        "rain",
        "swdown",
        "arjv",
        "control_salinity",
        "control_inudate",
        "qair",
        "istp",
    ):
        np.testing.assert_array_equal(base[key], target[key])
    w, q = target["humrel"], target["qsurf"]
    old, oldq = base["humrel"], base["qsurf"]
    yield "full", w, q
    yield "fixed_water", old, q
    yield "fixed_q", w, oldq
    yield "fixed_both", old, oldq
    for width in (48, 12, 6, 2):
        yield f"mean{width}", group_mean(w, width), q
    lag = np.r_[q[0, 0], target["qair"].ravel()[:-1]].reshape(q.shape)
    yield "air", w, lag
    yield "hour_six", group_mean(w, 2), lag + group_mean(q - lag, 12)
    yield "slow", target["vegstress"].mean(1, keepdims=True).repeat(48, axis=1), q


def replay(base, target, template, calc):
    import numpy as np

    from jax_orchidee.sechiba.enerbil import qsat_moisture_qsatcalc

    data = {
        k: target[k]
        for k in (
            "veget",
            "veget_max",
            "t2m",
            "pb",
            "swdown",
            "ca",
            "temp_growth",
            "arjv",
            "control_salinity",
            "control_inudate",
            "vcmax",
            "lai",
        )
    }
    data["qsatt"] = np.asarray(qsat_moisture_qsatcalc(data["t2m"].ravel(), data["pb"].ravel())).reshape(-1, 48)
    predictions = {}
    for label, water, humidity in variants(base, target):
        env = dict(data, humrel=water, qsurf=humidity)
        days = len(water)
        parts = []
        for start in range(0, days, 16):
            ix = np.minimum(start + np.arange(16), days - 1)
            parts.append(np.asarray(calc({k: v[ix] for k, v in env.items()}, template)))
        y = np.concatenate(parts)[:days]
        verify(np.isfinite(y).all(), label)
        if label == "full":
            np.testing.assert_allclose(y, target["gpp"], atol=1e-10, rtol=0)
            gap = float(abs(y - target["gpp"]).max())
        predictions[label] = y.sum(1)
    return predictions, gap


def canopy(inputs, template):
    import jax

    from .canopy_cost import at_frame

    data, light, area = template
    args = {**data, **{k: v.reshape(data[k].shape) for k, v in inputs.items()}}
    return jax.vmap(at_frame)(args, light, area, inputs["lai"], inputs["vcmax"])[0]


def periods(site):
    if site == "359":
        return [("week", 0, 7)]
    return [("Jan", 0, 31), ("Feb", 31, 59), ("Mar", 59, 90), ("Apr1-5", 90, 95), ("all", 0, 95)]


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import write_csv
    from .canopy_cost import capture, prepare

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "runtime")
    start = time.perf_counter()
    frames, _, _, _, template_sha = capture(args.root)
    template = prepare(frames)
    calc = jax.jit(jax.vmap(canopy, in_axes=(0, None)))
    records, groups, meta = [], [], []
    for site in args.sites:
        for pct in (100, 110, 90):
            f, c, info = load_pair(args.control, args.recorded, site, pct)
            if pct == 100:
                base, ref = f, info["control"]
            for key in ("checkpoint_sha256", "forcing_sha256", "arjv"):
                verify(info["control"][key] == ref[key], key)
            np.testing.assert_allclose(
                info["control"]["parameters"], np.array(ref["parameters"]) * [pct / 100, 1, 1, 1], rtol=0, atol=1e-12
            )
            preds, gap = replay(base, f, template, calc)
            if pct == 100:
                unperturbed = preds
            info["max_frame_gap"] = gap
            meta.append(info)
            shallow = only_second(f["roots"])
            lit = f["swdown"] > 0
            for i in range(len(lit)):
                records.append(
                    dict(
                        site=site,
                        pct=pct,
                        day=i + 1,
                        gpp=c["GPP"][i],
                        npp=c["NPP"][i],
                        agb=c["AGB"][i],
                        bgb=c["BGB"][i],
                        transpir=f["transpir"][i].sum(),
                        vcmax=f["vcmax"][i, 0],
                        lai=f["lai"][i, 0],
                        shallow=shallow[i].sum(),
                        end_layers=(f["roots"][i, -1] > 0).sum(),
                        rain=f["rain"][i].sum(),
                        lit_water=f["humrel"][i, lit[i]].mean(),
                        **{k: v[i] for k, v in preds.items()},
                    )
                )
            for label, lo, hi in periods(site):
                sl = slice(lo, hi)
                y = preds["full"][sl]
                delta = y - unperturbed["full"][sl]
                for name, value in preds.items():
                    diff = value[sl] - unperturbed[name][sl]
                    groups.append(
                        dict(
                            site=site,
                            pct=pct,
                            period=label,
                            case=name,
                            reference=y.sum(),
                            estimate=value[sl].sum(),
                            delta=delta.sum(),
                            response=diff.sum(),
                            response_error=(diff - delta).sum(),
                            daily_response_abs=abs(diff - delta).sum(),
                            daily_gpp_abs=abs(value[sl] - y).sum(),
                            npp=c["NPP"][sl].sum(),
                            transpir=f["transpir"][sl].sum(),
                            end_agb=c["AGB"][hi - 1],
                            end_bgb=c["BGB"][hi - 1],
                        )
                    )
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "days.csv", records)
    write_csv(args.output / "periods.csv", groups)
    result = dict(
        sources=meta,
        template_sha=template_sha,
        seconds=time.perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print("checked", len(records), "days", result["seconds"], result["peak_mib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "control", "recorded", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sites", nargs="+", choices=list(DAYS), default=list(DAYS))
    parser.add_argument("--cpu", type=int, default=2)
    run(parser.parse_args())
