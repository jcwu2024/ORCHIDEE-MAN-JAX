"""Read-only verification of the 20261227 ecosystem-derivative evidence.

Run via python -m research.compact_physics.checks.readback_ecograd_20261227.
Only the two registered pilots and approved D7 receipts named in the manifests
are inputs. No model compilation, training, pickle deserialization or writes
to existing evidence. Supply --export for a new, empty table directory.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
COLUMNS = ("GPP", "NPP", "AGB", "BGB", "resp_maint", "resp_growth")
SITES = {"141": "141.0-075.0", "249": "249.0-113.0"}
FOCUS = {
    "141": (2, 5, 7, 15, 22, 28, 227, 229, 389, 390, 391, 393, 730),
    "249": (2, 28, 46, 47, 48, 88, 89, 90, 365),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def raw(path, pin):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin, str(path))
    return data


def table(name):
    with (HERE / name).open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def archive(folder, key, pin):
    with np.load(io.BytesIO(raw(folder / (key + ".npz"), pin)), allow_pickle=False) as z:
        return dict(z)


def load(folder, pin):
    require(
        json.loads((folder / "complete.json").read_bytes()) == {"report": pin}
        and not (folder / "failure.json").exists(),
        "unsealed",
    )
    return json.loads(raw(folder / "run.json", pin))


def scaled(a, b):
    return np.abs(a - b) / (1e-6 + 1e-4 * np.maximum(abs(a), abs(b)))


def accumulated(a):
    scores = np.cumsum(a[:, :6], axis=0) / np.arange(1, len(a) + 1)[:, None]
    scores[:, 2:4] = a[:, 2:4]
    return scores


def signed(base, minus, plus, h):
    return np.stack(((base - minus) / h, (plus - base) / h, (plus - minus) / (2 * h)))


def first(a):
    hit = np.argwhere(a > 1)
    return int(hit[0, 0] + 1) if len(hit) else None


def check_zero(a, b, expected):
    """Recompute the indicated control, preserving the sign bit of zero."""
    require(a.dtype == b.dtype == np.float64 and a.shape == b.shape, "control format")
    require(np.all(np.isfinite(a)) and np.all(np.isfinite(b)), "control values")
    changed = np.count_nonzero(a.view("u8") != b.view("u8"))
    require(expected == dict(bits_changed=changed, max_abs=abs(a - b).max()), "control mismatch")


def route_check(report):
    expected = table("D7_FORWARD.tsv")
    require(len(expected) == len(report["sites"]) == 14, "D7 coverage")
    for row, data in zip(expected, report["sites"], strict=True):
        batch = data["original"]
        require(
            data["use"] == row["use_sha"]
            and data["site"] == row["site"]
            and data["unified"] == row["unified"]
            and data["strict"] == bool(int(row["old_strict"]))
            and batch == dict(sha=row["batch_sha"], fields=158, values=43475274),
            "D7 original",
        )
        if data["unified"] == "compact":
            require(
                data["budget"]["biomass"]
                and data["budget"]["processes"]
                and data["signed"]["passed"]
                and data["with_unified_targets"]["sha"] != batch["sha"],
                "D7 overlap",
            )
        else:
            require("with_unified_targets" not in data, "no alternate targets")


def slopes(out, code, mode, folder, r, spec, old):
    cold = mode == "sweep"
    origin = archive(folder, "base", r["base"])
    base = origin["obs"][:, :6]
    u = 0 if cold else r["inlet_clock"] // 48
    require(len(base) == r["last_clock"] // 48 - u, "clock")
    if cold:
        require(r["frozen_base"]["bits_changed"] == 0, "baseline control")
        np.testing.assert_array_equal(origin["events"][:364], 0)
        for probe in old["probes"]:
            gap = scaled(np.asarray(old["jvp"]), np.asarray(probe["difference"]))
            misses = int(np.count_nonzero(gap > 1))
            require(gap.shape == (4, 7, 6) and misses == probe["gap"]["misses"] and misses > 0, "frozen miss count")
            out["frozen"].append(dict(site=code, h=probe["step"], misses=misses, total=gap.size, peak_scaled=gap.max()))
    else:
        require(r["zero"]["bits_changed"] == 0 and r["archive_delta"]["max_abs"] <= 1e-8, "local control")
        require(all(max(val["closure"].values()) < 1e-8 for val in r["calls"]), "local carbon")
    take = [n - 1 for n in spec["prefix_days"]] if cold else [len(base) - 1]
    if cold:
        np.testing.assert_allclose(accumulated(base)[take], old["base"], rtol=1e-12, atol=1e-11)
    for name, data in r["axes"].items():
        i = spec["params"].index(name)
        tangent = archive(folder, name, data["tangent"])
        j = tangent["jvp"][:, :6]
        primal = tangent["primal"]
        np.testing.assert_allclose(primal, origin["obs"], atol=2e-9, rtol=1e-10)
        require(abs(primal - origin["obs"]).max() == data["primal"]["max_abs"], "primal drift")
        require([v["h"] for v in data["probes"]] == spec["original_h"] + spec["extra_h"], "probe grid")
        if cold:
            require(data["frozen_jvp"]["bits_changed"] == 0, "frozen JVP")
        for p in data["probes"]:
            h = p["h"]
            arms = archive(folder, f"{name}-{h:g}", p["sha"])
            pair = arms["obs"][:, :, :6]
            values = np.stack((j, *signed(base, *pair, h)))
            scores = np.stack([accumulated(a) for a in values])
            if cold:
                np.testing.assert_array_equal(values[:, 0, [0, 1]], 0)
            recorded = (
                np.stack((old["jvp"][i], *p["prefix"]))
                if cold
                else np.asarray(p["window_jvp_left_right_central"])[:, None, :]
            )
            np.testing.assert_allclose(scores[:, take], recorded, rtol=1e-12, atol=1e-11)
            if cold and h in spec["original_h"]:
                np.testing.assert_array_equal(arms["events"][:, :364], 0)
                require(p["frozen_fd"]["bits_changed"] == 0, "frozen FD")
                target = next(g for g in old["probes"] if g["step"] == h)
                np.testing.assert_array_equal(recorded[3], target["difference"][i])
            daily = scaled(j, values[3])
            prefix = scaled(scores[0], scores[3])
            # Keep the individual days distinct from flux averages over the
            # original prefixes. An independent model can compare these
            # rows without opening a foreign restart, run.json or NPZ file.
            for day in FOCUS[code]:
                if not u < day <= u + len(base):
                    continue
                pos = day - 1 - u
                for goal, k in enumerate(COLUMNS):
                    a, b, c, d = values[:, pos, goal]
                    out["day_scores"].append(
                        dict(
                            site=code,
                            mode=mode,
                            parameter=name,
                            h=h,
                            original=int(h in spec["original_h"]),
                            first_day=u + 1,
                            day=day,
                            goal=k,
                            base=base[pos, goal],
                            minus=pair[0, pos, goal],
                            plus=pair[1, pos, goal],
                            jvp=a,
                            left=b,
                            right=c,
                            central=d,
                            scaled=daily[pos, goal],
                        )
                    )
            for idx, n in enumerate(take):
                for goal, k in enumerate(COLUMNS):
                    a, b, c, d = recorded[:, idx, goal]
                    out["scores"].append(
                        dict(
                            site=code,
                            mode=mode,
                            parameter=name,
                            h=h,
                            original=int(h in spec["original_h"]),
                            first_day=u + 1,
                            last_day=n + 1 + u,
                            goal=k,
                            jvp=a,
                            left=b,
                            right=c,
                            central=d,
                            scaled=scaled(a, d),
                        )
                    )
            if cold:
                out["onsets"].append(
                    dict(
                        site=code,
                        axis=name,
                        h=h,
                        first_day=first(daily),
                        first_prefix=first(prefix),
                        first_absolute_above_1e_3=first(abs(j - values[3]) / 1e-3),
                    )
                )
                if code == "141" and h == 1e-6:
                    sign = -1 if i == 1 else 1
                    for side in (sign, -sign):
                        delta = pair[(side + 1) // 2] - base - h * side * j
                        for n, value in enumerate(delta[388:], 389):
                            out["carry"].append(
                                dict(
                                    axis=name,
                                    multiplier_offset=h * side,
                                    day=n,
                                    **dict(zip(COLUMNS, value, strict=True)),
                                )
                            )


def replays(out, code, folder, report):
    # USDA_MCR and USDA_MCS for these two textures only (hydrol.py 69,107).
    # Fortran constantes_soil_var.f90 347-349 specifies 50 intervals.
    low, high = {"141": (0.034, 0.46), "249": (0.065, 0.41)}[code]
    linked, pin = report["trace"]
    parent = folder.parent / linked
    trace = load(parent, pin)
    directions = {}
    for key, probe in report["probes"].items():
        days = probe["day"]
        data = archive(folder, key, probe["file"])
        require(max(c["max_abs"] for c in probe["control"].values()) <= 2e-9, "inlet replay")
        for name, value in data.items():
            if name.startswith("base.masks."):
                out["decisions"].append(
                    dict(
                        site=code,
                        stage="probes",
                        axis=probe["axis"],
                        day=days,
                        field=name.split(".")[-1],
                        active=np.count_nonzero(value),
                        size=value.size,
                    )
                )
        for mode, m in probe["modes"].items():
            for row in m["steps"]:
                h = row["h"]
                j = np.asarray(m["jvp"])
                f = np.asarray(row["values"])
                np.testing.assert_allclose(scaled(j, f[2]), row["scaled"], rtol=0, atol=0)
                out["inlets"].append(
                    dict(
                        site=code,
                        axis=probe["axis"],
                        day=days,
                        mode=mode,
                        h=h,
                        gpp_jvp=j[0],
                        gpp_left=f[0, 0],
                        gpp_right=f[1, 0],
                        gpp_central=f[2, 0],
                        agb_jvp=j[2],
                        agb_central=f[2, 2],
                        bgb_jvp=j[3],
                        bgb_central=f[2, 3],
                        max_scaled=max(row["scaled"]),
                        switches=json.dumps(row["changes"], separators=(",", ":")),
                    )
                )
                if mode != "trajectory":
                    continue
                for sign, changes in enumerate(row["changes"]):

                    def taps(k):
                        return [data[x + "." + k] for x in ("base", f"trajectory_{h:g}_{sign}")]

                    for k in [a[5:] for a in data if a.startswith("base.") and data[a].dtype.kind in "biu"]:
                        a, b = taps(k)
                        require((np.argwhere(a != b) + 1).tolist() == changes.get(k, []), "decision replay")
                    for step, layer in changes.get("detail.after_bin_i", []):
                        rec = dict(
                            site=code,
                            axis=probe["axis"],
                            offset=h * (2 * sign - 1),
                            day=days,
                            clock=48 * (days - 1) + step,
                            step=step,
                            layer=layer,
                        )
                        for k in (
                            "before_mc_used",
                            "before_bin_i",
                            "after_mc_used",
                            "after_bin_i",
                            "after_a",
                            "after_b",
                            "after_d",
                            "after_k",
                            "entering",
                        ):
                            a, b = taps("detail." + k)
                            rec["base_" + k] = a[step - 1, layer - 1]
                            rec["side_" + k] = b[step - 1, layer - 1]
                        # The observed lookup index is the evidence. This
                        # extrapolation is only a local prediction on ice-free
                        # layers without an intervening infiltration change.
                        axis = probe["axis"]
                        if (
                            step > 1
                            and rec["base_entering"] == 0
                            and rec["base_before_mc_used"] == rec["base_after_mc_used"]
                        ):
                            if axis not in directions:
                                directions[axis] = archive(parent, axis, trace["files_by_call"][axis])["half.mc"]
                            slope = directions[axis][trace["half_days"].index(days), step - 2, layer - 1]
                            idx = max(rec["base_after_bin_i"], rec["side_after_bin_i"])
                            rec["boundary"] = low + (idx - 1) * (high - low) / 50
                            rec["mc_jvp"] = slope
                            if slope:
                                rec["estimated_offset"] = (rec["boundary"] - rec["base_after_mc_used"]) / slope
                        for k in ("mc", "roots", "us", "growth", "humrel", "gpp"):
                            a, b = taps("detail." + k)
                            for t in (step - 1, step):
                                if t < len(a):
                                    rec[k + ("_now" if t == step - 1 else "_next")] = np.max(abs(b[t] - a[t]))
                        out["switches"].append(rec)


def transfers(out, code, folder, r):
    z = archive(folder, "chain", r["result"])
    days = np.asarray(r["days"])
    require((days[:27] == np.arange(2, 29)).all(), "early coverage")
    require(np.all(z["base"][:, 0] >= 0), "signed daily pathway")
    np.testing.assert_allclose(z["replay"], z["base"], rtol=1e-10, atol=2e-9)
    for field, n in r["flags"].items():
        mask = z["mask." + field]
        require(np.count_nonzero(mask) == n, "decision count")
        for dd, v in zip(days, mask, strict=True):
            out["decisions"].append(
                dict(site=code, stage="chain", axis="all", day=dd, field=field, active=np.count_nonzero(v), size=v.size)
            )
    for axis, rows in r["axes"].items():
        np.testing.assert_allclose(z[axis + ".chain"], z[axis + ".jvp"], rtol=1e-10, atol=2e-9)
        for p in rows["probes"]:
            require(not any(p["changes"]), "changed canopy or carbon decisions")
            tag = f"{axis}-{p['h']:g}"
            gap = z[tag + ".fd"] - z[axis + ".jvp"]
            parts = z[tag + ".transfer"]
            residue = z[tag + ".residual"]
            np.testing.assert_array_equal(gap - parts.sum(0), residue)
            for i, k in enumerate(("GPP", "NPP", "AGB", "BGB")):
                for day in [*days, 0]:
                    if day == 0 and i >= 2:
                        continue

                    def sample(a):
                        if day == 0:
                            # Day 1 has zero flux and zero flux response on all arms.
                            return a[:27, i].sum() / 28
                        return a[days == day, i].item()

                    out["transfer"].append(
                        dict(
                            site=code,
                            axis=axis,
                            h=p["h"],
                            goal=k,
                            day=day or "mean_1_28",
                            central_minus_jvp=sample(gap),
                            residual=sample(residue),
                            **{n: sample(a) for n, a in zip(r["groups"], parts, strict=True)},
                        )
                    )


def roundoff(out, folder, r):
    for key, row in r["checks"].items():
        arr = archive(folder, key, row["file"])
        for k in ("gpp", "humrel", "qsurf", "mc", "surface"):
            f, t, b, c, unit = [arr[name + "." + k] for name in ("fd", "tangent", "entry", "each", "unit_qsurf")]
            require(np.isfinite([f, t, b, c, unit]).all(), "interval audit")
            out["intervals"].append(
                dict(
                    axis=row["axis"],
                    day=row["day"],
                    h=row["h"],
                    field=k,
                    peak=max(abs(f - t).ravel()),
                    peak_entry=max(abs(b - t).ravel()),
                    peak_feedback=max(abs(c - b).ravel()),
                    peak_local=max(abs(f - c).ravel()),
                    peak_response_to_qsurf=max(abs(unit).ravel()),
                    gpp_gap=(f - t).sum() if k == "gpp" else "",
                    gpp_local=(f - c).sum() if k == "gpp" else "",
                )
            )


def verify_trace(out, code, folder, r, baseline, s):
    """Check each daily output against the untapped scan, keeping JVP and primal distinct."""
    stamps = np.arange(1, 731) * 48
    keep = np.array(r["half_days"])
    require(np.all(np.diff(keep) > 0) and keep[0] == 2 and keep[-1] <= 730, "half-hour windows")
    for name, pin in r["files_by_call"].items():
        z = archive(folder, name, pin)
        values = z["daily.obs"]
        if "daily.clock" in z:
            np.testing.assert_array_equal(z["daily.clock"], stamps)
        if name == "base":
            expected = archive(baseline, name, s["base"])["obs"]
        elif name in s["axes"] or name.endswith("-primal"):
            axis = name.split("-")[0]
            kind = "jvp" if name == axis else "primal"
            expected = archive(baseline, axis, s["axes"][axis]["tangent"])[kind]
        else:
            tag, side = name.rsplit("-", 1)
            axis = tag.split("-")[0]
            probe = next(p for p in s["axes"][axis]["probes"] if f"{axis}-{p['h']:g}" == tag)
            expected = archive(baseline, tag, probe["sha"])["obs"][["minus", "plus"].index(side)]
        np.testing.assert_allclose(values, expected, atol=2e-9, rtol=1e-10)
        changed = np.count_nonzero(values.view("u8") != expected.view("u8"))
        delta = abs(values - expected).max()
        if name not in s["axes"]:
            require(changed == 0, "tap changed primal")
        out["controls"].append(dict(site=code, run="trace", arm=name, bits_changed=changed, max_abs=delta))
        for k, v in z.items():
            require(np.isfinite(v).all(), name + " " + k)
            if k.startswith("half."):
                require(v.shape[:2] == (len(keep), 48), "source steps")


def paired(out, code, left, right):
    """Engine-local signed scores are computed before comparing the two engines."""
    folder, r = left
    other, s = right
    require(
        r["engine"] == "compact" and s["engine"] == "full_jax" and r["axes"].keys() == s["axes"].keys(), "engine pair"
    )
    for k in ("identity", "inlet_clock", "last_clock", "params", "fixed_arjv", "files", "through"):
        require(r[k] == s[k], k)
    a, b = [archive(f, "base", rec["base"])["obs"] for f, rec in (left, right)]
    base_err = abs(a - b).max()
    start = r["inlet_clock"] // 48
    for axis, row in r["axes"].items():
        t = s["axes"][axis]
        ja, jb = [archive(f, axis, item["tangent"])["jvp"][:, :6] for f, item in ((folder, row), (other, t))]
        for p, q in zip(row["probes"], t["probes"], strict=True):
            require(p["h"] == q["h"], "step mismatch")
            h = p["h"]
            sa, sb = [np.asarray(i["window_jvp_left_right_central"]) for i in (p, q)]
            own_a, own_b = scaled(sa[0], sa[3]), scaled(sb[0], sb[3])
            data = [archive(f, f"{axis}-{h:g}", item["sha"])["obs"][:, :, :6] for f, item in ((folder, p), (other, q))]
            fd, gd = [(d[1] - d[0]) / (2 * h) for d in data]
            days = [first(scaled(j, d)) for j, d in ((ja, fd), (jb, gd))]
            out["paired"].append(
                dict(
                    site=code,
                    axis=axis,
                    first_day=start + 1,
                    last_day=r["last_clock"] // 48,
                    h=h,
                    compact_own=own_a.max(),
                    native_own=own_b.max(),
                    compact_first_daily=days[0] + start if days[0] else None,
                    native_first_daily=days[1] + start if days[1] else None,
                    base_ten=base_err,
                    perturbed_six=abs(data[0] - data[1]).max(),
                    peak_daily_jvp=abs(ja - jb).max(),
                    peak_daily_fd=abs(fd - gd).max(),
                    peak_window_jvp=abs(sa[0] - sb[0]).max(),
                    peak_window_fd=abs(sa[3] - sb[3]).max(),
                )
            )
            for i in range(len(a)):
                out["daily"].append(
                    dict(
                        site=code,
                        axis=axis,
                        h=h,
                        day=start + 1 + i,
                        compact_max_scaled=scaled(ja[i], fd[i]).max(),
                        native_max_scaled=scaled(jb[i], gd[i]).max(),
                        max_jvp_gap=abs(ja[i] - jb[i]).max(),
                        max_fd_gap=abs(fd[i] - gd[i]).max(),
                        compact_gpp_jvp=ja[i, 0],
                        compact_gpp_central=fd[i, 0],
                        native_gpp_jvp=jb[i, 0],
                        native_gpp_central=gd[i, 0],
                    )
                )


def gains(out, folder, r):
    for key, case in r["checks"].items():
        x = archive(folder, key, case["file"])
        total = x["direct"] + sum(x["via." + name] for name in case["via"])
        gap = x["fd"] - x["enter"]
        np.testing.assert_allclose(total, gap, atol=2e-10, rtol=1e-9)
        np.testing.assert_array_equal(x["arm_masks"], np.broadcast_to(x["mask"], x["arm_masks"].shape))
        for name, v in zip(r["decisions"], x["mask"].T, strict=True):
            out["decisions"].append(
                dict(
                    site="141",
                    stage="gain",
                    axis=case["axis"],
                    day=case["day"],
                    field=name,
                    active=np.count_nonzero(v),
                    size=v.size,
                    h=case["h"],
                )
            )
        for name, value in case["via"].items():
            rew = x["via." + name].sum()
            require(rew == value, "source contribution")
            out["feedback"].append(
                dict(probe=key, source=name, gpp=rew, all_sources=gap.sum(), local=x["direct"].sum())
            )
        if "by_step" not in x:
            continue
        np.testing.assert_array_equal(np.tril(x["by_step"]), 0)
        np.testing.assert_allclose(x["by_step"].sum(0) + x["direct"], gap, atol=2e-10, rtol=1e-9)
        for t, contribution in enumerate(x["by_step"].sum(1)):
            out["source_times"].append(
                dict(
                    probe=key,
                    step=t + 1,
                    clock=48 * (case["day"] - 1) + t + 1,
                    gpp=contribution,
                    limit_raw=2 * case["h"] * x["error.fast.soil.limit"][t],
                    base_limit=x["nominal.fast.soil.limit"][t],
                )
            )
        for axis in ("qsurf", "temperature"):
            j = x[axis + ".jvp"]
            for h in (1e-4, 1e-5, 1e-6, 1e-7):
                stem = f"{axis}.{h:g}"
                minus, plus = x[stem + ".pair"]
                fd = (plus - minus) / (2 * h)
                changes = np.count_nonzero(x[stem + ".masks"] != x["mask"])
                out["exchange"].append(
                    dict(
                        probe=key,
                        input=axis,
                        increment=(0.02 if axis == "qsurf" else 1.0) * h,
                        decisions=changes,
                        peak_scaled=scaled(j, fd).max(),
                        primal_error=abs(x[axis + ".primal"] - x["exchange"]).max(),
                    )
                )


def exact_changes(a, t):
    """Exact integration of binary64 nodes in the linear HYDROL column sum.

    Each interval contributes two 3:1 endpoint terms divided by 8. Combine
    adjacent contributions for this audit only. No subprocess or model change.
    """
    from fractions import Fraction

    def column(arm, k):
        nodes = [Fraction.from_float(float(value)) for value in a[arm + "." + k][t]]
        dz = a["dz"]
        return sum(Fraction.from_float(float(dz[i])) * (nodes[i] + nodes[i - 1]) / 2 for i in range(1, len(nodes)))

    def difference(k):
        return column("plus", k) - column("minus", k)

    def measured(k):
        return Fraction.from_float(float(a["plus." + k][t])) - Fraction.from_float(float(a["minus." + k][t]))

    observed = measured("tmc") - measured("tmc_d")
    exact = difference("mc") - difference("mc_d")
    return float(observed), float(exact), float(observed - exact)


def bare_budget(out, folder, r):
    for key, case in r["checks"].items():
        a = archive(folder, key, case["file"])

        def get(k):
            return a["budget." + k]

        def budget(tag):
            return a[tag + ".tmc"] - a[tag + ".tmc_d"] - a[tag + ".bottom"]

        np.testing.assert_array_equal(budget("base"), get("water"))
        np.testing.assert_array_equal(budget("plus") - budget("minus"), get("delta_water"))
        np.testing.assert_array_equal(budget("linear"), get("linear_water"))
        for mode in ("base", "minus", "plus"):
            require(all(not value["bits_changed"] for value in case["control"][mode].values()), "budget zero control")
        require(not any(case["changes"].values()), "changed bare switches")
        np.testing.assert_allclose(2 * case["h"] * a["measured"], get("local_limit"), rtol=0, atol=1e-19)
        for field, v in a.items():
            if field.startswith("mask."):
                for kind in ("plus", "minus", "jvp"):
                    np.testing.assert_array_equal(a[kind + "_" + field], v)
        np.testing.assert_array_equal(np.tril(a["response"]), 0)
        jac = a["response"].sum(1)
        np.testing.assert_allclose(a["measured"] @ jac, case["by_field"], rtol=1e-12, atol=1e-15)
        for name, value in case["contribution"].items():
            np.testing.assert_allclose(get(name) @ jac / (2 * case["h"]), value, rtol=1e-12, atol=1e-15)
        for t in range(48):
            summed, exact, rounding = exact_changes(a, t)
            np.testing.assert_allclose(rounding, get("aggregation")[t], rtol=0, atol=1e-19)
            row = dict(
                probe=key,
                step=t + 1,
                clock=48 * (case["day"] - 1) + t + 1,
                daily_gpp_per_limit=jac[t],
                propagated_gpp=a["measured"][t] * jac[t],
                original_gap=2 * case["h"] * a["measured"][t],
                stored_column_delta=summed,
                exact_column_delta=exact,
                aggregation_roundoff=rounding,
                gpp_via_aggregation=rounding * get("sensitivity")[t] * jac[t] / (2 * case["h"]),
                gpp_via_layer_residual=get("layers")[t] * get("sensitivity")[t] * jac[t] / (2 * case["h"]),
            )
            for k, v in a.items():
                if k.startswith(("base.", "budget.", "mask.")) and v.ndim == 1:
                    row[k] = v[t]
            out["evaporation"].append(row)


def event_controls(out, code, r, z, tangent):
    """Compare the three finite differences without reassigning a JVP to a tapped run."""
    for h in (1e-5, 1e-6):
        minus, plus = (z[f"{side * h:g}"] for side in (-1, 1))
        fd = {k: (plus[k] - minus[k]) / (2 * h) for k in ("daily", "plain", "parent")}
        for day in (390,) if code == "141" else (47, 89):
            pos = day - r["first_day"]
            for k, goal in enumerate(COLUMNS):
                prior = fd["parent"][pos, k]
                out["event_controls"].append(
                    dict(
                        site=code,
                        engine=r["engine"],
                        day=day,
                        parameter=r["axis"],
                        h=h,
                        goal=goal,
                        parent_jvp=tangent[pos, k],
                        parent_central=prior,
                        parent_gap=prior - tangent[pos, k],
                        plain_central=fd["plain"][pos, k],
                        observed_central=fd["daily"][pos, k],
                        observation_shift=fd["daily"][pos, k] - fd["plain"][pos, k],
                        window_shift=fd["plain"][pos, k] - prior,
                    )
                )


def tiles(out, code, items):
    site = SITES[code]
    key = ["january", "reference"] if code == "141" else ["local", "native"]
    models = {}
    for mode, name in zip(("mirror", "parent"), key, strict=True):
        folder, r = items[mode, site]
        source, s = items[name, site]
        require(source.name == r["plain_source"][0], "observer parent")
        raw(source / "run.json", r["plain_source"][1])
        require(r["engine"] == s["engine"] and r["first_day"] == s["first_day"], "inlet")
        offsets = ("base", "-1e-05", "1e-05", "-1e-06", "1e-06")
        require(set(r["observations"]) == set(offsets), "original probes")
        models[mode] = {}
        tag = r["axis"]
        for offset in offsets:
            info = r["observations"][offset]
            z = archive(folder, offset, info["file"])
            if offset == "base":
                base = z
                parent = archive(source, "base", s["base"])["obs"]
            else:
                h = abs(float(offset))
                pair = next(a for a in s["axes"][tag]["probes"] if a["h"] == h)
                parent = archive(source, f"{tag}-{h:g}", pair["sha"])["obs"][int(float(offset) > 0)]
            models[mode][offset] = z
            z["parent"] = parent[: len(z["daily"])]
            require(max(info["closure"].values()) < 1e-8, "observation carbon")
            check_zero(z["daily"], z["parent"], info["parent_delta"])
            check_zero(z["daily"], z["plain"], info["control"])
            np.testing.assert_allclose(z["daily"], z["parent"], atol=2e-9, rtol=1e-10)
            np.testing.assert_allclose(z["daily"], z["plain"], atol=2e-9, rtol=1e-10)
            np.testing.assert_array_equal(z["clock"], np.arange(r["first_clock"], r["last_clock"] + 1))
            np.testing.assert_allclose(z["gpp"].reshape(-1, 48).sum(1), z["daily"][:, 0], atol=1e-13, rtol=1e-13)
            for phase in ("before_i", "after_i"):
                changed = np.argwhere(z[phase] != base[phase])
                require(
                    [[int(z["clock"][i]), int(k + 1)] for i, k in changed] == info["events"][phase], "native decisions"
                )
            for i, k in np.argwhere(z["after_i"] != base["after_i"]):
                clock = z["clock"][i]
                out["tile_events"].append(
                    dict(
                        site=code,
                        engine=r["engine"],
                        parameter=tag,
                        offset=offset,
                        clock=clock,
                        day=(clock - 1) // 48 + 1,
                        step=(clock - 1) % 48 + 1,
                        layer=k + 1,
                        base=base["after_i"][i, k],
                        side=z["after_i"][i, k],
                        mc_used=base["mc_used"][i, k],
                        shifted=z["mc_used"][i, k],
                        diffusion=base["d"][i, k],
                        shifted_diffusion=z["d"][i, k],
                        humrel_change=z["humrel"][i] - base["humrel"][i],
                        gpp_change_next=z["gpp"][i + 1] - base["gpp"][i + 1] if i + 1 < len(z["gpp"]) else None,
                    )
                )
            out["controls"].append(
                dict(
                    site=code,
                    run=mode,
                    arm=offset,
                    **info["control"],
                    parent_bits=info["parent_delta"]["bits_changed"],
                    parent_max=info["parent_delta"]["max_abs"],
                    same_shape_recheck=int(r["same_shape_recheck"]),
                    window_bits=np.count_nonzero(z["plain"].view("u8") != z["parent"].view("u8")),
                    window_max=abs(z["plain"] - z["parent"]).max(),
                )
            )
        event_controls(out, code, r, models[mode], archive(source, tag, s["axes"][tag]["tangent"])["jvp"])
    for offset, compact in models["mirror"].items():
        native = models["parent"][offset]
        np.testing.assert_array_equal(compact["clock"], native["clock"])
        for field in ("before_i", "after_i", "mc_used", "a", "b", "d", "k", "mc", "roots", "us", "humrel", "gpp"):
            a, b = compact[field], native[field]
            out["tile_comparison"].append(
                dict(
                    site=code,
                    arm=offset,
                    field=field,
                    values=a.size,
                    changed=np.count_nonzero(a != b),
                    max_abs=abs(a - b).max(),
                )
            )


def resource(name, r):
    measured = r["builds"].values() if "builds" in r else []
    return dict(
        name=name,
        cpu_s=r["cpu_s"],
        wall_s=r["wall_s"],
        peak_mib=r["peak_mib"],
        lower_cpu_s=sum(v["lower"]["cpu_s"] for v in measured),
        compile_cpu_s=sum(v["compile"]["cpu_s"] for v in measured),
        calls_cpu_s=sum(v["cpu_s"] for v in r.get("calls", ())),
        calls=len(r.get("calls", ())),
    )


def reports(base, spec, out):
    items = {}
    sources = {}
    for row in table("ECO_RUNS.tsv"):
        name, stage = row["name"], row["stage"]
        f = base / name
        require(f.resolve().parent == base.resolve() and f.name == name, "run path")
        pin = row["sha256"]
        if stage == "failed":
            r = json.loads(raw(f / "failure.json", pin))
            require(r["error"] and not (f / "complete.json").exists(), "failed attempt")
        else:
            r = load(f, pin)
            require(not (r["registered"] or r["training_ready"]), "diagnostic only")
            require(r["runtime"] == spec["runtime"] and r["cpu"] == 20, "runtime")
            out["resources"].append(resource(name, r))
            key = stage, row["site"]
            require(key not in items, "ambiguous rerun")
            items[key] = f, r
        require(row["commit"] == r["commit"] and r["physics"] == spec["physics"], "code base")
        for file, digest in r["sources"].items():
            require(Path(file).name == file and len(digest) == 64 and digest.isalnum(), "source filename")
            if digest not in sources:
                raw(base / "source-by-sha256" / digest / file, digest)
                sources[digest] = file
    for (_, site), (_, r) in items.items():
        for name, target in (("sweep", "sweep"), ("trace", "trace"), ("interval", "round"), ("gain", "gain")):
            if name in r:
                linked, _ = items[(target, site)]
                require(linked.name == r[name][0], "run link")
                raw(linked / "run.json", r[name][1])
    return items


def render(rows):
    s = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(s, fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode("utf-8")


def main():
    from collections import defaultdict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    base = args.root / "outputs/research/compact-physics/20261227-ecograd"
    spec = json.loads((HERE / "ECO_CASES.json").read_bytes())
    require(spec == json.loads((base / "ECO_CASES.json").read_bytes()), "protocol")
    out = defaultdict(list)
    items = reports(base, spec, out)
    route_check(items.pop(("d7", "D7"))[1])
    for code, cfg in zip(SITES, spec["cases"], strict=True):
        site = cfg["site"]
        require(site == SITES[code], "unexpected site")
        for name in ("sweep", "trace", "chain", "probes", "local", "native", "mirror", "parent"):
            require((name, site) in items, f"missing {name}: {site}")
        if code == "141":
            require(
                all((name, site) in items for name in ("round", "gain", "bare", "january", "reference")), "141 windows"
            )
        source = cfg["files"]["frozen"]
        frozen = load((args.root / source["path"]).parent, source["sha256"])
        require(not frozen["passed"] and frozen["prefix_days"] == spec["prefix_days"], "original gate")
        tiles(out, code, items)
        src = items[("sweep", site)]
        paired(out, code, items["local", site], items["native", site])
        if code == "141":
            paired(out, code, items["january", site], items["reference", site])
        for key in list(items):
            mode, s = key
            if site != s:
                continue
            folder, r = items.pop(key)
            require(
                r["site"] == site
                and r["identity"] == cfg["identity"]
                and r["files"] == cfg["files"]
                and r["params"] == cfg["params"]
                and r["fixed_arjv"] == cfg["fixed_arjv"],
                "inputs",
            )
            if mode in {"sweep", "native", "local", "january", "reference"}:
                slopes(out, code, mode, folder, r, spec, frozen)
            elif mode == "trace":
                verify_trace(out, code, folder, r, *src)
            elif mode == "probes":
                replays(out, code, folder, r)
            elif mode == "chain":
                transfers(out, code, folder, r)
            elif mode == "round":
                roundoff(out, folder, r)
            elif mode == "gain":
                gains(out, folder, r)
            elif mode == "bare":
                bare_budget(out, folder, r)
            elif mode in ("mirror", "parent"):
                # Checked together before the station is removed from items.
                continue
            else:
                raise ValueError(mode)
    require(not items, "unmatched cases")
    if args.export:
        args.export.mkdir(exist_ok=False)
    for name, values in out.items():
        content = render(values)
        if args.export:
            with (args.export / (name + ".tsv")).open("xb") as f:
                f.write(content)
        else:
            require((base / "tables" / (name + ".tsv")).read_bytes() == content, name)
        print(name, len(values), hashlib.sha256(content).hexdigest()[:16])


if __name__ == "__main__":
    main()
