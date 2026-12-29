"""Compare independent effects, bitwise controls and timing, only from recorded arrays."""

import numpy as np

from ..global_validation.domain_readback import require
from . import clocks
from .compare import peak


def bits(a, b):
    require(a.keys() == b.keys(), "field set")
    result = {}
    for name, v in a.items():
        w = b[name]
        require(v.shape == w.shape and v.dtype == w.dtype, "type " + name)
        if v.tobytes() != w.tobytes():
            result[name] = peak(v.astype(float) - w.astype(float))
    return dict(fields=len(a), values=sum(v.size for v in a.values()), differences=result)


def previous(a, b):
    """Compare an earlier Compact window with the current one, without mixing state."""
    a.match(b)
    results = {}
    for key in ("window", "daily", "end", "years", "isolated", "snow-9529", "snow-9551"):
        if key not in a.meta["files"] or key not in b.meta["files"]:
            continue
        earlier, later = a.read(key), b.read(key)
        require(earlier.keys() <= later.keys(), "lost " + key)
        results[key] = bits(earlier, {k: later[k] for k in earlier})
    return results


def isolated(run):
    """Effect of replacing only ALT history on actual flows at the annual operator."""
    z = run.read("isolated")
    x = run.read("window")
    day = run.read("daily")["obs"]
    first = 17521
    n = 28 * 48
    idx = (x["clock"] >= first) & (x["clock"] < first + n)
    metrics = ("roots_in", "us_in", "humrel", "exit_humrel", "growth", "roots", "us", "rootsink", "gpp", "transpir")
    for key in metrics:
        data = x[key][idx]
        np.testing.assert_array_equal(z["same." + key].reshape(data.shape), data)
    np.testing.assert_array_equal(z["same.obs"], day[365:393])
    rows = {}
    for option in ("same", "shallow", "thin", "zero"):
        gap = {}
        for key in metrics:
            a = z[option + "." + key]
            d = np.abs(a - z["same." + key]).reshape(n, -1).max(1)
            loc = np.flatnonzero(d > 1e-8)
            gap[key] = dict(first_above_tolerance=int(first + loc[0]) if len(loc) else None, max_abs=float(d.max()))
        delta = z[option + ".obs"] - z["same.obs"]
        depth = float(z[option + ".limit"])
        roots = z[option + ".roots_in"][0, 0]
        if depth > 0:
            require((roots[z[option + ".znh"] >= depth] == 0).all(), "root below limit")
        rows[option] = dict(
            depth=depth,
            positive_inlet_nodes=int((roots > 0).sum()),
            gap=gap,
            agb_bgb=delta[-1, 2:4].tolist(),
            gpp_npp=delta[:, :2].sum(0).tolist(),
        )
    return rows


def budget(table):
    gpp, npp, _, _, maint, growth, live, seed, death, turn = table.T
    require(seed[0] > 0 and not seed[1:].any() and not (live < 0).any(), "carbon source")
    live_error = np.diff(np.r_[0.0, live]) - seed - npp + death + turn
    npp_error = gpp - npp - maint - growth
    return dict(
        live=peak(live_error),
        npp=peak(npp_error),
        cumulative_live=float(live_error.sum()),
        cumulative_npp=float(npp_error.sum()),
        all_ok=peak(live_error) < 1e-8 and peak(npp_error) < 1e-8,
    )


def climate(natural, cross):
    """Weather effects include the whole relocated event. Never label this an ice-only effect."""
    a, b = natural.meta["input"], cross.meta["input"]
    require(a["name"] == "natural" and b["name"] == "cross" and b["intervention"], "climate arms")
    for key in "plan columns site deck parameters effective flags date0 initial templates salinity tide".split():
        require(a[key] == b[key], "different " + key)
    require(b["unaltered_raw"] == a["weather"][0]["raw"] and b["weather"][1:] == a["weather"][1:], "weather control")
    base = natural.read("daily")["days"]
    changed = cross.read("daily")["days"]
    d = changed - base
    first = np.flatnonzero(np.any(abs(d) > 1e-8, axis=1))
    w = natural.read("window")
    y = cross.read("window")
    k = w["clock"]
    match = np.searchsorted(y["clock"], k)
    y = {name: v[match] for name, v in y.items()}
    np.testing.assert_array_equal(k, y["clock"])
    rows = {}
    for julian in [365, 366, 368, 393, 395, 421]:
        sl = (k > 17520) & (k <= julian * 48)
        rows[julian] = dict(agb_bgb=d[julian - 1, 2:4].tolist(), integrated_gpp_npp=d[:julian, :2].sum(0).tolist())
        if sl.any() and k[-1] >= julian * 48:
            i = np.flatnonzero(sl)[-1]
            rows[julian].update(
                us_sum_gap=float((y["us"][i] - w["us"][i]).sum()),
                supply_gap=float(y["exit_humrel"][i] - w["exit_humrel"][i]),
                cumulative_uptake_gap=float((y["rootsink"][sl] - w["rootsink"][sl]).sum()),
            )
    return dict(first_above_tolerance=int(first[0] + 1) if len(first) else None, post=rows)


def controls(run):
    m = run.meta
    require(m["finished"] and m["ctrl_exact"], "not completed " + run.label)
    if run.arm.startswith("full-"):

        def native(one):
            require(
                one["plain"]["digests"] == one["watch"]["digests"] and len(one["plain"]["digests"]), "full controls"
            )
            delta = one.get("compare", one.get("observe_delta"))
            require(not delta["bits_different"], "full readout")
            return len(one["plain"]["digests"])

        if run.arm in ("full-cross", "full-repeat", "full-neighbor", "full-warm"):
            require(m["restart"]["clock"] == 17520 and m["1962"]["annual"]["identical"], "annual")
            return dict(cold_day_once=True, blocks=sum(native(m[k]) for k in ("1961", "1962")), annual=17520)
        return dict(cold_day_once=True, blocks=native(m))
    out = []
    for row in m["controls"]:
        require(row["first"] - 1 == int(run.read("before-" + str((row["first"] - 1) // 48))["column.clock"]), "anchor")
        for k in ("watch", "reload"):
            require(not row[k]["bits_different"], "readout or replay")
        out.append([row["first"], row["last"], row["watch"]["values"], row["reload"]["values"]])
    require(out, "empty controls")
    cuts = []
    for row in m.get("in_snow", []):
        for k in ("decoded", "continuous", "reload"):
            require(not row[k]["bits_different"], "partial day control")
        snap = run.read("snow-" + str(row["clock"]))
        x = run.read("window")
        i = np.searchsorted(x["clock"], row["clock"])
        n = row["prefix"]
        require(int(snap["state.column.clock"]) == row["clock"] and row["clock"] % 48 == n and row["snow"] > 0, "cut")
        for field, src in (
            ("gpp", "gpp"),
            ("air", "temp_air"),
            ("vegstress", "growth"),
            ("stempdiag", "stempdiag"),
            ("shumdiag", "shumdiag"),
        ):
            np.testing.assert_array_equal(snap["prefix." + field], x[src][i + 1 - n : i + 1])
        cuts.append([row["clock"], n, row["continuous"]["values"]])
    if run.arm.startswith("snow"):
        require(len(cuts) == 2, "need in-snow controls")
    return dict(blocks=out, cuts=cuts)


def timings(m):
    """Don't sum two ranks' wall clocks or count a Slurm job step twice."""
    basic = {k: m[k] for k in ("wall_s", "cpu_s", "rss_kib", "host", "job", "finished", "code")}
    basic["prepared_s"] = m.get("prepared")
    groups = {}
    if "compact" in m:
        tracked = m["compact"]
        for name, build in tracked["builds"].items():
            calls = [row for row in tracked["calls"] if row["kernel"] == name]
            wall = [v["wall_s"] for v in calls]
            cpu = [v["cpu_s"] for v in calls]
            groups[name] = dict(
                lower_s=build["lower"]["wall_s"],
                compile_s=build["compile"]["wall_s"],
                n=len(wall),
                execute_s=sum(wall),
                execute_cpu_s=sum(cpu),
                median_s=float(np.median(wall)) if wall else None,
                first_s=wall[0] if wall else None,
                following_median_s=float(np.median(wall[1:])) if len(wall) > 1 else None,
            )
        if "old_vs_new" in m:
            clocks = [[v["clock"] for v in tracked["calls"] if v["kernel"] == k] for k in ("run28", "old28")]
            require(clocks[0] == clocks[1] and len(clocks[0]) > 1, "unequal timed segments")
            basic["same_blocks"] = clocks[0]
    elif "cold_s" in m:
        basic["cold_s"] = m["cold_s"]
        candidates = [("probe", m.get("block", {}))]
        for key in ("", "1961", "1962"):
            for mode in ("plain", "watch"):
                candidates.append((key + mode, (m if not key else m.get(key, {})).get(mode, {})))
        for name, z in candidates:
            if "build" in z:
                b = z["build"]
                groups[name] = dict(
                    lower_s=b["lower_s"],
                    compile_s=b["compile_s"],
                    n=len(z["timing"]),
                    execute_s=sum(v["wall_s"] for v in z["timing"]),
                    execute_cpu_s=sum(v["cpu_s"] for v in z["timing"]),
                )
    return dict(**basic, groups=groups)


def describe(run):
    x = run.read("window")
    daily = run.read("daily")
    require(daily["carbon.valid"].all(), "carbon")
    np.testing.assert_array_equal(daily["clock"], 48 * np.arange(1, len(daily["days"]) + 1))
    return dict(
        events=clocks.events(x),
        carry=clocks.handoff(x),
        activity=clocks.activity(x, run.grid),
        budget=budget(daily["days"]),
        controls=controls(run),
        timings=timings(run.meta),
    )
