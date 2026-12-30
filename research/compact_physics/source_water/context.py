"""Read returned data only. Attribute a measured soil diagnostic, not a station trajectory.

Restrict the thermal recurrence to snow-free archived clocks. Retain real
snowfall, nonzero liquid/ice differences and annual root resets in a separate
two-year census. Do not apply a half-hour root test to an end-of-day target.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import inventory
from ..renewal import departures, records
from . import evidence, profile_check, snow_input, summary

PROFILE = "dacd0eca2194656aa68b8083b66812b2a305adfee6615765ad7be5c20b1506fa"
THERMAL = "55cd1b89505696fd340e03f94ad45d2ad6308859beacf2eaf270475548d98796"
INPUTS = "7a417690d82cba80988145f97a060caaa0882a6a0bae71a952d396bee2942f23"


def read_table(path, pin):
    return list(csv.DictReader(inventory.pinned(path, pin).decode().splitlines(), delimiter="\t"))


def profile(z, pre, end, selected):
    """thermosoil_profile 1807-13,1828-31 and diaglev 3503-09, explicit scheme, cover=0."""

    def heat(name):
        return z[pre + "fast.thermal." + name][selected, 0]

    skin = z[end + "surface"][selected]
    c = np.column_stack([heat("cgrnd_snow")[:, -1], heat("cgrnd")[:, :, 1]])
    d = np.column_stack([heat("dgrnd_snow")[:, -1], heat("dgrnd")[:, :, 1]])
    t = z[end + "temperature"][selected]
    verify(c.shape == d.shape == t.shape == (len(skin), 32), "thermal geometry")
    np.testing.assert_array_equal(t[:, :11], z[end + "stempdiag"][selected])
    estimate = np.empty_like(t)
    for j in range(32):
        estimate[:, j] = c[:, j] + d[:, j] * (skin if j == 0 else estimate[:, j - 1])
    return c, d, t, skin, abs(t - estimate).max()


def decompose(f, c):
    """Exact ordered difference of two recorded linear recurrences, not a feedback intervention."""
    a, b, t, x, _ = f
    A, B, T, y, _ = c
    surface, stored = np.empty_like(t), np.empty_like(t)
    for j in range(t.shape[1]):
        surface[:, j] = b[:, j] * ((y - x) if j == 0 else surface[:, j - 1])
        direct = A[:, j] - a[:, j] + (B[:, j] - b[:, j]) * (y if j == 0 else T[:, j - 1])
        stored[:, j] = direct if j == 0 else direct + b[:, j] * stored[:, j - 1]
    return surface, stored, T - t - surface - stored


def diagnose(home):
    report = records.data(home / "thermal-read-01/report.json", THERMAL)
    data = records.data(home / "results/thermal-profile.json", PROFILE)
    verify(
        not data["release"]
        and not report["release"]
        and data["pins"] == profile_check.PINS
        and data["script"] == sha(Path(profile_check.__file__).read_bytes()),
        "profile",
    )
    voted = read_table(home / "thermal-read-01/cells.tsv", report["files"]["cells"])
    cells = {(v["site"], int(v["k"]), int(v["level"])): float(v["gap"]) for v in voted if v["field"] == "stempdiag"}
    transitions, terms, peaks = [], [], []
    for key, years in data["cases"].items():
        dest = home / "results/thermal-02" / key
        m = records.data(dest / "run.json", profile_check.PINS[key])
        site = m["input"]["site"]
        for year, row in years.items():
            z, v = (records.load(dest, m, name + "-" + year) for name in ("full", "paired"))
            clock = z["clock"]
            np.testing.assert_array_equal(clock, v["clock"])
            np.testing.assert_array_equal(clock, [item["k"] for item in row["rows"]])
            # No implicit mixing of pre- and post-snow surface temperature.
            select = v["snow"].reshape(len(clock)) == 0
            for group, pre, end in [(z, "full.", "actual."), (v, "own.", "live.")]:
                for field in (pre + "fast.surface.frac_snow_veg", pre + "pack.snowdz", end + "snowdz", end + "melt"):
                    select &= (group[field].reshape(len(clock), -1) == 0).all(axis=1)
            full = profile(z, "full.", "actual.", select)
            own = profile(v, "own.", "live.", select)
            surface, coeff, err = decompose(full, own)
            peaks.append(
                dict(
                    site=site,
                    year=year,
                    recorded=len(clock),
                    used=int(select.sum()),
                    full_K=full[-1],
                    compact_K=own[-1],
                    decomposition_K=abs(err).max(),
                )
            )
            for i, k in enumerate(clock[select]):
                for j in range(11):
                    slot = (site, int(k), j + 1)
                    if slot not in cells:
                        continue
                    gap = cells.pop(slot)
                    verify(gap == own[2][i, j] - full[2][i, j], "changed thermal cell")
                    terms.append(
                        dict(
                            site=site,
                            **summary.clocks(k),
                            level=j + 1,
                            actual_K=gap,
                            surface_K=surface[i, j],
                            carried_coeff_K=coeff[i, j],
                            residual_K=err[i, j],
                        )
                    )
            for previous, current in zip(row["rows"], row["rows"][1:]):
                if previous["k"] + 1 != current["k"]:
                    continue
                if previous["under_full"] and not current["under_full"]:
                    transitions.append(
                        dict(
                            site=site,
                            **summary.clocks(current["k"]),
                            gain=row["gain"],
                            still_under_compact=current["under_compact"],
                            **{k: v for k, v in current.items() if k != "k"},
                        )
                    )
    verify(not cells, "unattributed temperature failures")
    return dict(thermal=terms, columns=peaks, transitions=transitions)


def phase(mc, liquid, frozen, dz):
    """Trapezoidal TMC of contemporaneous differences on nodes with a positive frozen fraction."""
    verify(
        mc.shape == liquid.shape == frozen.shape
        and mc.shape[1] == len(dz) == 11
        and dz[0] == 0
        and (dz[1:] > 0).all()
        and np.isfinite(mc + liquid + frozen).all()
        and np.all((frozen >= 0) & (frozen <= 1)),
        "ice sample",
    )
    width = (dz + np.r_[dz[1:], 0.0]) * 0.5
    mask = (mc > liquid) & (frozen > 0)
    return ((mc - liquid) * mask * width).sum(axis=1)


def factors(liquid, prev, dz, mat):
    """hydrol_soil 6585-6602,6665-66, mineral tree, occupied layer mask is inherited."""
    sm = departures.layers(liquid, dz)
    w, f = (departures.layers(np.full_like(liquid, mat["mc" + n + "_mineral"]), dz) for n in ("w", "f"))
    weights = np.clip((sm - w) / (mat["pcent"] * (f - w)) * (f - w) / (f - w), 0, 1)
    weights[:, 0] = 0
    weights[prev == 0] = 0
    total = weights.sum(1, keepdims=True)
    verify((total > 0).all(), "zero mass is a different branch")
    return weights / total, weights


def roots(site, steps, f, c, config):
    """Inspect actual half-hour discrepancies separately from the 730 supervised daily vectors."""
    delta = c["roots"] - f["step_roots"]
    ids = np.argwhere(abs(delta) > 1e-8 + 1e-10 * abs(f["step_roots"]))
    for i, j in ids:
        verify(0 < i < len(steps) - 1 and steps[i] % 17520 != 1, "missing inlet")
        entry = dict(
            site=site,
            **summary.clocks(steps[i]),
            level=j + 1,
            gap=delta[i, j],
            next_peak=abs(delta[i + 1]).max(),
            compact_sink_next=c["rootsink"][i + 1].sum(),
        )
        for tag, obj, name in [("full", f, "step_roots"), ("compact", c, "roots")]:
            prev = obj[name][[i - 1]]
            calc, w = factors(obj["liquid"][[i]], prev, np.array(config["dz_mm"]), config["materials"])
            actual = obj[name][[i]]
            entry.update(
                {
                    tag + "_" + k: v
                    for k, v in dict(
                        support_changes=np.count_nonzero((prev > 0) != (actual > 0)),
                        total=w.sum(),
                        weight=w[0, j],
                        reconstructed=abs(actual - calc).max(),
                        us_gap=abs(obj["us"][i] - w * calc).max(),
                        root=actual[0, j],
                        exit_humrel=obj["exit_humrel"][i, 0],
                        gpp_next=obj["gpp"][i + 1, 0],
                    ).items()
                }
            )
        yield entry


def census(old, home):
    source = records.data(home / "inputs-01/report.json", INPUTS)
    views = read_table(home / "inputs-01/views.tsv", source["views"])
    refs = records.data(old / "readout-03/report.json", snow_input.REFERENCES)["checks"]
    labels = records.data(old / "labels-01/report.json", snow_input.LABELS)["checks"]
    totals, days, root = [], [], []
    for key in snow_input.CASES:
        site = refs[key]["site"]
        base = old / "results/probes-01/train" / site
        folder = old / "results" / ("onsite-01" if key in ("warm", "natural") else "window-01") / key
        m = records.data(base / "run.json", labels[site]["receipt"])
        other = records.data(folder / "run.json", refs[key]["receipt"])
        verify(
            m["input"]["role"] == "train"
            and other["compact_trial"] == labels[site]["receipt"]
            and m["witness"]["unchanged"]
            and other["ctrl_exact"]
            and not m["release"]
            and not other["release"],
            "training probes only",
        )
        (view,) = [x for x in views if x["site"] == site]
        side = records.load(base, m, "side")
        mother = records.load(base, m, "mother")
        cut = records.load(base, m, "cut-1961")
        verify(records.tree_signature(cut) == source["states"][site]["state"], "year boundary")
        steps = np.arange(1, 35041)
        np.testing.assert_array_equal(mother["clock"], steps[47::48])
        c = {k: a.reshape(len(steps), -1) for k, a in side.items()}
        c["gpp"] = mother["gpp"].reshape(-1, 1)
        for name, before in [
            ("mc", "previous_mc"),
            ("snow_mass", "previous_snow"),
            ("soilcap", "soilcap_in"),
            ("soilflx", "soilflx_in"),
            ("us", "us_in"),
            ("store_out", "store_in"),
        ]:
            np.testing.assert_array_equal(c[name][:-1], c[before][1:])
        for name in ("liquid", "frozen", "snowdz", "snowtemp", "snowheat", "snowliq", "snowgrain", "mc", "roots", "us"):
            field = (
                name
                if name in ("liquid", "frozen")
                else ("pack." if name.startswith("snow") else "column.fast.soil.soil.") + name
            )
            np.testing.assert_array_equal(c[name][17519], cut[field].ravel())
        reroot = abs(c["roots"][:-1] - c["roots_in"][1:]).max(axis=1)
        np.testing.assert_array_equal(np.flatnonzero(reroot), [17519])
        native = [records.load(folder, other, f"native-{y}") for y in (1961, 1962)]
        f = {
            k: np.concatenate([d[k] for d in native]).reshape(len(steps), -1)
            for k in ("step_mc", "liquid", "frozen", "snowdz", "step_roots", "exit_humrel", "gpp", "us", "clock")
        }
        np.testing.assert_array_equal(f["clock"][:, 0], steps)
        np.testing.assert_array_equal(f["step_roots"][47::48], np.concatenate([d["roots"] for d in native]))
        np.testing.assert_array_equal(c["roots"][47::48], mother["roots"])
        root.extend(roots(site, steps, f, c, m["input"]))
        dz = np.asarray(m["input"]["dz_mm"])
        own = phase(c["mc"], c["liquid"], c["frozen"], dz)
        full = phase(f["step_mc"], f["liquid"], f["frozen"], dz)
        layer = (c["snowdz"] > 0).any(1)
        has = (f["snowdz"] > 0).any(1)
        verify(layer.sum() == int(view["snow_layer_steps"]), "snow census")
        for ix in np.flatnonzero(((own > 0) | (full > 0) | layer | has) & (steps % 48 == 0)):
            days.append(
                dict(
                    site=site,
                    **summary.clocks(steps[ix]),
                    ice_mm=own[ix],
                    full_ice_mm=full[ix],
                    layer=layer[ix],
                    full_layer=has[ix],
                )
            )
        rdelta = abs(f["step_roots"] - c["roots"])
        totals.append(
            dict(
                site=site,
                steps=len(steps),
                snow_forcing=int(view["snow_steps"]),
                layer_steps=layer.sum(),
                layer_at_day_end=layer[47::48].sum(),
                layer_disagreements=np.count_nonzero(layer != has),
                ice_steps=(own > 0).sum(),
                ice_disagreements=np.count_nonzero((own > 0) != (full > 0)),
                peak_mm=own.max(),
                peak_ice_diff_mm=abs(own - full).max(),
                ice_at_day_end=(own[47::48] > 0).sum(),
                day_end_peak_mm=own[47::48].max(),
                ice_at_1961_end_mm=own[17519],
                layer_at_1961_end=layer[17519],
                root_reset=reroot[17519],
                root_mask_flips=np.count_nonzero((c["roots"] > 0) != (f["step_roots"] > 0)),
                halfhour_root_peak=rdelta.max(),
                daily_root_peak=rdelta[47::48].max(),
                snow_balance=abs(c["snow_balance"]).max(),
                energy_balance=abs(c["energy_balance"]).max(),
                release=False,
            )
        )
    return dict(phase=totals, boundaries=days, roots=root)


def analyze(root, tag):
    parent = root / inventory.ROOT
    home = parent / evidence.NEW
    dest = home / tag
    verify(re.fullmatch("context-[0-9]{2}", tag) and not dest.exists(), "new destination")
    rows = {**diagnose(home), **census(parent / evidence.OLD, home)}
    dest.mkdir()
    tables = {k: summary.write_rows(dest / (k + ".tsv"), v) for k, v in rows.items()}
    report = dict(
        thermal=THERMAL,
        profile=PROFILE,
        inputs=INPUTS,
        tables=tables,
        release=False,
        training=False,
        script=sha(Path(__file__).read_bytes()),
    )
    print({k: len(v) for k, v in rows.items()}, records.write(dest / "report.json", records.encode(report)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("tag")
    args = cli.parse_args()
    analyze(args.root.resolve(strict=True), args.tag)
