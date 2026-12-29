"""Offline comparison of the 249 native cross-year extension. Never a producer.

The same-platform test compares independent cold-event trajectories.
Responses additionally require the original-weather complete JAX control,
which was run on Windows. Keep that distinction in every output.
"""

import argparse
import csv
import json
import pickle
import re
import subprocess
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.feedback import PARTS

from ..global_validation.domain_readback import Records, require
from . import annual, chain, compare, findings, longterm, review, windows
from .records import WINTER, checked_deck, digest

OLD = "820f26cae50705a59edfab853b6c178a97b44a39aa2320f5e5955700c4e6aca7"
REPORT = "9a77fa1fac35e57274517bdffeac9ddb77e28a9c3dd4259a6ecbd9c57cc87d4c"
ROOT = annual.ROOT / "compact-physics"
ABOVE = [0, 1, 3, 8, 10, 9, 11]
BELOW = [2, 4, 5]
KEPT = (
    "column.fast.humrel",
    "column.fast.qsurf",
    "column.fast.thermal.ptn",
    "column.fast.soil.soil.mc",
    "column.fast.soil.soil.roots",
    "column.fast.soil.soil.us",
    "liquid",
    "frozen",
    "altmax",
)


def endpoints(year, day, ref, fields):
    """Full grid AE, actual liquid, auxiliary ice and both retained depth slots."""
    prefix = day + "."
    source = {k.removeprefix(prefix): v for k, v in ref.items() if k.startswith(prefix)}
    ours = dict(annual.projection(fields), **annual.phase.phase_only(fields), altmax=fields["active.altmax"][0])
    expected = 17520 * (year - 1961) + (48 if day == "first" else 17520)
    require(int(source["column.clock"]) == int(ours["column.clock"]) == expected, "misaligned state")
    metrics = annual.pairs.check.fields_match(source, ours)

    def mask(z):
        return z["column.fast.soil.soil.roots"] > 0

    require(metrics["fields"] == 47 and metrics["samples"] == 467, "changed boundary scope")
    worst = max(metrics["metrics"], key=lambda k: metrics["metrics"][k]["max_scaled"])
    return dict(
        year=year,
        role=day,
        clock=expected,
        count=metrics["samples"],
        over=metrics["beyond"],
        scaled=metrics["max_scaled"],
        worst=worst,
        root_mask_changes=int((mask(source) != mask(ours)).sum()),
        root_nodes_full=int(mask(source).sum()),
        root_nodes_compact=int(mask(ours).sum()),
        humrel_full=float(source["column.fast.humrel"]),
        humrel_compact=float(ours["column.fast.humrel"]),
        depth_full=float(source["altmax"][1]),
        depth_compact=float(ours["altmax"][1]),
        ice_full=compare.peak(source["frozen"]),
        ice_compact=compare.peak(ours["frozen"]),
        gap_full=compare.peak(source["column.fast.soil.soil.mc"] - source["liquid"]),
        gap_compact=compare.peak(ours["column.fast.soil.soil.mc"] - ours["liquid"]),
        **{"err_" + k: metrics["metrics"][k]["max_abs"] for k in KEPT},
    ), {k: v for k, v in metrics["metrics"].items() if v["beyond"]}


def summary(full, compact):
    """All absolute daily and annual differences are Compact minus native."""
    require(full.shape == compact.shape and len(full) % 365 == 0 and len(full) >= 730, "need annual overlap")
    eq = compare.daily(full, compact, 1)
    err = compact - full
    split = {}
    for j, key in enumerate(windows.FIELDS):
        x = abs(err[:, j])
        bad = np.flatnonzero(x > 1e-8)
        split[key] = dict(
            over=len(bad),
            peak=float(x.max()),
            first=int(bad[0]) + 1 if bad.size else None,
            worst=int(np.argmax(x)) + 1,
            signed_total=float(err[:, j].sum()) if j not in (2, 3, 6) else None,
            annual_abs_sum=float(x.reshape(-1, 365).sum(1).max()) if j not in (2, 3, 6) else None,
        )
    return dict(
        score=eq,
        by_field=split,
        sign_NPP=int((np.sign(full[:, 1]) != np.sign(compact[:, 1])).sum()),
        full_budget=findings.budget(full),
        compact_budget=findings.budget(compact),
        daily_ok=not (eq["over"] or eq["zero_gpp_errors"] or eq["signs"]),
    )


def responses(perturbed, natural):
    """Descriptive effect of the nine-field displacement relative to each model's own weather."""
    require(perturbed.shape == natural.shape and len(perturbed) % 365 == 0 and len(perturbed) >= 730, "unmatched years")
    y = perturbed - natural
    ends = y[364::365, 2:4]
    require((natural[-1, 2:4] > 0).all(), "relative denominator")
    allocation = {windows.FIELDS[i]: float(y[:, i].sum()) for i in (0, 1, 4, 5, 7, 8, 9)}
    allocation.update(
        live=float(y[-1, 6]), balance=float(y[-1, 6] - y[:, 1].sum() - y[:, 7].sum() + y[:, 8].sum() + y[:, 9].sum())
    )
    return dict(
        terminal=ends[-1].tolist(),
        percent=(100 * ends[-1] / natural[-1, 2:4]).tolist(),
        largest_absolute=abs(ends).max(0).tolist(),
        peak_year=(1961 + abs(ends).argmax(0)).tolist(),
        net=(ends[-1] - ends[0]).tolist(),
        peak_increment=abs(np.diff(ends, axis=0)).max(0).tolist(),
        carbon_gC_m2=allocation,
    )


def yearly(natural, cross, end):
    """Yield stock, growth and flux responses. No fictitious predecessor in 1961."""
    for y in range(1961, end + 1):
        j = y - 1961
        k = 365 * j
        sl = slice(k, k + 365)
        out = {"year": y}
        for role in ["reference", "table"]:
            suffix = "full" if role == "reference" else "compact"
            base, altered = natural[role], cross[role]
            for t, v in (("source", base), ("cold", altered)):
                for m, key in enumerate(windows.FIELDS[:4]):
                    label = f"{suffix}_{t}_{key}"
                    out[label] = float(v[k + 364, m] if m >= 2 else v[sl, m].sum())
                    if m >= 2:
                        out[label + "_increment"] = float(v[k + 364, m] - v[k - 1, m]) if j else ""
                out[f"{suffix}_{t}_zero_gpp"] = int((v[sl, 0] == 0).sum())
            for key in windows.FIELDS[:4]:
                out[f"{suffix}_response_{key}"] = out[f"{suffix}_cold_{key}"] - out[f"{suffix}_source_{key}"]
        for key in windows.FIELDS[:4]:
            out[f"paired_{key}"] = out[f"compact_cold_{key}"] - out[f"full_cold_{key}"]
            out[f"response_error_{key}"] = out[f"compact_response_{key}"] - out[f"full_response_{key}"]
        out["paired_daily_peak"] = compare.peak(cross["reference"][sl] - cross["table"][sl])
        out["paired_zero_mismatch"] = int(((cross["reference"][sl, 0] == 0) != (cross["table"][sl, 0] == 0)).sum())
        yield out


def stocks(pools, days):
    """StomateLpj 2210–2246, modelout.py 352–361. No reference to increments."""
    require(len(PARTS) == 12 and pools.shape == (len(days), 12) and days.shape[1:] == (10,), "pool schema")
    expected = np.stack((0.02 * pools[:, ABOVE].sum(1), 0.02 * pools[:, BELOW].sum(1), pools.sum(1)), axis=1)
    actual = days[:, [2, 3, 6]]
    require(np.isfinite(expected).all() and np.isfinite(actual).all(), "nonfinite stocks")
    gap = abs(expected - actual)
    require(compare.peak(gap) <= 1e-8, "incorrect biomass reconstruction")
    return gap.max(0).tolist()


def compartments(natural, cross):
    """All 12 compartments in gC/m². Dry-matter responses only for AGB/BGB organs."""
    n = len(cross["reference"]) // 365
    require(n > 0 and len(cross["reference"]) == n * 365, "need complete cold years")
    arrays, checks = {}, {}
    for k, inputs in (("source", natural), ("cold", cross)):
        for model, values, readings in [
            ("full", inputs["native_dec"], "reference"),
            ("compact", [z["column.plant.carbon"][:12] for z in inputs["dec"]], "table"),
        ]:
            tag = model + "_" + k
            arrays[tag] = v = np.stack(values[:n])
            checks[tag] = stocks(v, inputs[readings][364 : n * 365 : 365])
    d1 = arrays["full_cold"] - arrays["full_source"]
    d2 = arrays["compact_cold"] - arrays["compact_source"]
    rows = []
    for i in range(n):
        for j, name in enumerate(PARTS):
            dest = "AGB" if j in ABOVE else ("BGB" if j in BELOW else "excluded")
            rows.append(
                dict(
                    year=1961 + i,
                    pool=name,
                    component=dest,
                    **{k + "_gC_m2": float(v[i, j]) for k, v in arrays.items()},
                    full_response_gC_m2=d1[i, j],
                    compact_response_gC_m2=d2[i, j],
                    full_contribution_Mg_ha=0.02 * d1[i, j] if dest != "excluded" else "",
                    compact_contribution_Mg_ha=0.02 * d2[i, j] if dest != "excluded" else "",
                )
            )
    return dict(
        part_names=PARTS,
        years=n,
        reconstruction_max_AGB_BGB_live=checks,
        pool_difference_cold_peak_gC_m2=compare.peak(arrays["compact_cold"] - arrays["full_cold"]),
        pool_response_error_peak_gC_m2=compare.peak(d2 - d1),
        full_terminal_effect_gC_m2=d1[-1].tolist(),
        compact_terminal_effect_gC_m2=d2[-1].tolist(),
    ), rows


def growth(base, other):
    """Changes between true annual endpoints. Exclude the establishment year."""
    require(base.shape == other.shape == (18250, 10), "50-year growth")
    a, b = (v[364::365, 2:4] for v in (base, other))
    out = {}
    for span in (1, 5, 15, 49):
        x, y = (v[span:] - v[:-span] for v in (a, b))
        out[str(span)] = dict(
            intervals=len(x),
            last_from=2010 - span,
            last_to=2010,
            base_last=x[-1].tolist(),
            other_last=y[-1].tolist(),
            effect_last=(y[-1] - x[-1]).tolist(),
            peak=abs(y - x).max(0).tolist(),
            signs_changed=(np.sign(y) != np.sign(x)).sum(0).tolist(),
        )
    return out


def periods(d):
    """Partition one within-engine weather response, without attributing it to ice."""
    require(d.shape == (18250, 10), "50-year response")

    def stop(year):
        return (year - 1960) * 365

    cuts = [0, 359, 365, 730, stop(1995), stop(2008), stop(2009), stop(2010)]
    labels = ["before", "six_days", "1962", "1963_1995", "1996_2008", "2009", "2010"]
    out = {}
    for label, lo, hi in zip(labels, cuts[:-1], cuts[1:], strict=True):
        z = d[lo:hi].sum(0)
        prev = d[lo - 1] if lo else np.zeros(10)
        stock = d[hi - 1] - prev
        residual = stock[6] - (z[1] + z[7] - z[8] - z[9])
        out[label] = dict(
            first=lo + 1,
            last=hi,
            days=hi - lo,
            GPP=float(z[0]),
            NPP=float(z[1]),
            maintenance=float(z[4]),
            growth_respiration=float(z[5]),
            establishment=float(z[7]),
            mortality=float(z[8]),
            turnover=float(z[9]),
            live_change=float(stock[6]),
            live_residual=float(residual),
            AGB_change=float(stock[2]),
            BGB_change=float(stock[3]),
            AGB_end=float(d[hi - 1, 2]),
            BGB_end=float(d[hi - 1, 3]),
        )
    return out


def long_response(natural, cross):
    """The matched cold pair and the two within-engine contrasts have different comparators."""
    result = {"cold_pair": growth(cross["reference"], cross["table"])}
    for tag, key in (("compact", "table"), ("full", "reference")):
        a, b = natural[key], cross[key]
        result[tag] = dict(growth=growth(a, b), periods=periods(b - a))
    return result


def late_windows(natural, cross):
    """Look back around the largest year-end response, using actual calendar halves.

    Only the ten daily columns have an independent full-JAX record.
    Biomass and the masks are exits. Positive roots do not measure uptake.
    """
    for year in (2008, 2009, 2010):
        start = (year - 1961) * 365
        for first, last in [(1, 181), (182, 365)]:
            sl = slice(start + first - 1, start + last)
            a, b = natural["daily"], cross["daily"]
            roots, other = (v["roots"][sl] > 0 for v in (a, b))
            counts = [v["ledger.water_available"][sl] for v in (a, b)]
            require(roots.shape == other.shape == (last - first + 1, 11), "window")
            for tag, inputs, mask, lit in zip(
                ("source", "cold"), (natural, cross), (roots, other), counts, strict=True
            ):
                x = inputs["daily"]
                measured, ref = inputs["table"][sl], inputs["reference"][sl]
                np.testing.assert_array_equal(measured, x["days"][sl])
                np.testing.assert_array_equal(x["ledger.active_roots"][sl], mask.sum(1))

                def nodes(row):
                    return ",".join(str(i + 1) for i in np.flatnonzero(row))

                def total(z, j):
                    return float(z[:, j].sum())

                prev = inputs["dec"][year - 1962]
                beginning = inputs["dawn"]
                us = prev["column.fast.soil.soil.us"]
                supply = prev["column.fast.humrel"]
                require(abs(us.sum() - supply) < 1e-8, "December root supply")
                require(int(prev["column.clock"]) == start * 48, "December predecessor")
                require(int(beginning["column.clock"][year - 1961]) == (start + 1) * 48, "January endpoint")
                yield dict(
                    year=year,
                    first=first,
                    last=last,
                    weather=tag,
                    compact_gpp=total(measured, 0),
                    full_gpp=total(ref, 0),
                    compact_npp=total(measured, 1),
                    full_npp=total(ref, 1),
                    compact_agb=measured[-1, 2],
                    full_agb=ref[-1, 2],
                    compact_bgb=measured[-1, 3],
                    full_bgb=ref[-1, 3],
                    compact_zero_days=int((measured[:, 0] == 0).sum()),
                    full_zero_days=int((ref[:, 0] == 0).sum()),
                    compact_minimum_temperature_K=x["ledger.heat_min"][sl].min(),
                    compact_mean_vegstress=x["carbon.growth_water"][sl].mean(),
                    compact_water_below_n_days=int((x["carbon.limit_w"][sl] < x["carbon.limit_n"][sl]).sum()),
                    compact_sunlit_supply_intervals=int(lit.sum()),
                    compact_count_disagrees_days=int((counts[0] != counts[1]).sum()),
                    compact_root_mask_disagrees_days=int((roots != other).any(1).sum()),
                    compact_first_exit_nodes=nodes(mask[0]),
                    compact_last_exit_nodes=nodes(mask[-1]),
                    compact_days_same_nodes_as_first=int((mask == mask[0]).all(1).sum()),
                    compact_previous_dec_nodes=nodes(prev["column.fast.soil.soil.roots"] > 0),
                    compact_previous_dec_altmax_m=float(prev["active.altmax"][0, 1]),
                    compact_previous_dec_humrel=float(supply),
                    compact_previous_dec_lai=float(prev["column.plant.lai"]),
                    compact_previous_dec_vcmax=float(prev["column.plant.vcmax"]),
                    compact_jan1_exit_humrel=float(beginning["column.fast.humrel"][year - 1961]),
                    compact_dec_lai=float(inputs["dec"][year - 1961]["column.plant.lai"]),
                )


def first_packet(parent, continuation, tail, prefix=chain.CROSS):
    """Input restricted to a program-created file pinned by the original commit."""
    path = parent.home / "step1.pkl"
    source = ROOT / path
    label, pin = {
        chain.CROSS: ("study-full-cross", "15b8f50016b074247b4473fa776e468871042a7e2f0ef6ae225601e9127276f4"),
        chain.REPEAT: ("follow-full-repeat", "49c8930565d26dc25873760911a61b9320d3308d69d8fe516241e102d6ff3e5e"),
    }[prefix]
    require(
        parent.archive.folder == ROOT
        and parent.label == label
        and parent.meta["origin"]["first_half_hour_sha"] == pin
        and source == source.resolve(strict=True),
        "native cold-start source",
    )
    first = pickle.loads(parent.archive.read(path, parent.meta["origin"]["first_half_hour_sha"]))
    require(
        chain.native_capture.first_packet_digest(first) == continuation["cold_step"] == chain.STEP1
        and int(first.tstep) == 0
        and int(first.source_clock_runtime.last_applied_istp) == 1,
        "cold digest",
    )
    return annual.at(first, tail.read("step1"), step=True)


def transferred(total, m):
    """Independent audit of the byte-identical days on a different host.

    Linux checks the original one-call audit twice. Keep the Windows one-call
    discrepancy, even when another reduction order reproduces every stored sum.
    A blocked sum is a witness, not evidence of the native internal loop size.
    """
    n = len(m["years"])
    require(total.shape == (365 * n, 10) and total.dtype == np.float64, "native days")
    for i in range(n):
        start = i * 365
        live = total[start - 1, 6] if start else 0.0
        row = chain.hybrid_run.audit(total[start : start + 365], live)
        require(row == m["years"][str(1961 + i)]["audit"], "annual native readback")
    single = chain.hybrid_run.audit(total, 0.0)
    block = 8192
    sums = {}
    for name, values in zip(chain.hybrid_run.FIELDS, total.T, strict=True):
        if name in single["sums"]:
            acc = 0.0
            for j in range(0, len(values), block):
                acc += float(values[j : j + block].sum())
            sums[name] = acc
    expected = m["audit"]
    require(dict(single, sums=sums) == expected, "blocked native readback")
    return dict(
        native_numpy=m["runtime"]["runtime"]["packages"]["numpy"],
        reader_numpy=np.__version__,
        annual_exact=n,
        daily_bytes_sha256=digest(total.tobytes()),
        one_call_exact=single == expected,
        native=expected,
        one_call=single,
        one_call_minus_native={k: x - expected["sums"][k] for k, x in single["sums"].items()},
        blocked_exact=True,
        block_rows=block,
    )


def load_progress(archive, new, old):
    data = WINTER / "results" / new["label"]
    root = archive.folder / data
    require(
        root.resolve(strict=True) == root
        and re.fullmatch("anchor-[0-9]{2}", new["label"])
        and re.fullmatch("[0-9]+", new["job"])
        and re.fullmatch("[0-9a-f]{40}", new["code"]),
        "chain folder",
    )
    m = json.loads(archive.read(data / "run.json", new["receipt"]))
    require(
        (root / "receipt").read_text().strip() == new["receipt"]
        and m["job"] == new["job"]
        and m["code"] == new["code"]
        and m["folder"].endswith("/compact-thaw-99dea913/" + new["label"])
        and m["arm"] == "chain"
        and m["finished"]
        and not m["release"],
        "wrong native run",
    )
    require(m["prefix"]["code"] == chain.PREFIX_CODE and m["prefix"]["december"]["state"] == chain.END, "prefix")
    for path, want in old["fixed_trees"].items():
        require(
            subprocess.check_output(
                ["git", "rev-parse", m["code"] + ":" + path], cwd=Path(__file__).parent, text=True
            ).strip()
            == want,
            "wrong physical library",
        )
    checked_deck(archive, m)
    archive.read(data / "years.jsonl", m["journal"])
    archive.read(data / "step1.pkl", m["origin"]["first_half_hour_sha"])
    archive.read(data / "overlap.npz", m["files"]["overlap"])
    lines = archive.read(WINTER / "site" / (new["label"] + ".log"), new["native_log"]).splitlines()
    marker = f"native chain read {m['through']} {m['complete_50']} ".encode()
    require(
        sum(line.startswith(marker) for line in lines) == 2 and lines[-1].startswith(b"verified chain "),
        "missing native one-call and separate receipt checks",
    )
    return data, m, transferred(chain.verified_days(root, m), m)


def when(day):
    return dict(year=1961 + day // 365, doy=1 + day % 365)


def signal(weather, baseline):
    """Timing and accounting are measured inside a single engine."""
    d = weather - baseline
    signals = {}
    for name, mask in [
        ("any_column_above_1e-8", (abs(d) > 1e-8).any(1)),
        ("different_zero_gpp", (weather[:, 0] == 0) != (baseline[:, 0] == 0)),
        ("agb_gt_001", abs(d[:, 2]) > 0.01),
        ("bgb_gt_001", abs(d[:, 3]) > 0.01),
        ("both_gt_001", (abs(d[:, 2:4]) > 0.01).all(1)),
    ]:
        hit = np.flatnonzero(mask)
        signals[name] = dict(days=len(hit), first=when(int(hit[0])) if hit.size else None)
    return dict(
        response=responses(weather, baseline),
        events=signals,
        before_day_360=compare.daily(baseline[:359], weather[:359], 1),
    )


def effects(cross, natural):
    """Never infer that the baseline used byte-identical radiation on both platforms."""
    n = len(cross["reference"])
    full = cross["reference"] - natural["reference"][:n]
    small = cross["table"][:n] - natural["table"][:n]
    a = full[364::365, 2:4]
    b = small[364::365, 2:4]
    return dict(
        platform="Full JAX cold on Explore, natural on Windows. Compact both on Explore.",
        forcing="Whole six-hour vectors, 1961 days 360-365 only. Not ice in isolation.",
        full=signal(cross["reference"], natural["reference"][:n]),
        compact=signal(cross["table"][:n], natural["table"][:n]),
        annual_error_peak=abs(a - b).max(0).tolist(),
        terminal_error=(b[-1] - a[-1]).tolist(),
        growth_error_peak=abs(np.diff(a - b, axis=0)).max(0).tolist(),
        annual_sign_changes=(np.sign(a) != np.sign(b)).sum(0).tolist(),
        daily_error_peak=abs(full - small).max(0).tolist(),
    )


def measure(archive, data, m, parent, tail, c, prefix=chain.CROSS):
    """Use the verified parent first step and only freshly exported native endpoints."""
    chain.parent_inputs(parent.meta["input"], m["input"], prefix)
    require(
        m["input"] == tail.meta["input"]
        and m["january"] == tail.meta["january"]
        and m["runtime"]["runtime"] == tail.meta["runtime"]["runtime"]
        and m["runtime"]["launcher"] == tail.meta["runtime"]["launcher"],
        "intervention, calendar or environment",
    )
    first = first_packet(parent, m, tail, prefix)
    samples = sum(v["samples"] for v in first.values())
    require(samples == 413, "origin scope")
    over = sum(v["beyond"] for v in first.values())
    history, states, failures, carbon = [], [], [], []
    for i in range(m["through"] - 1960):
        year = 1961 + i
        row = m["years"][str(year)]
        z = archive.packet(data / f"y-{year}.npz", row["file"])
        require(sum(k.startswith("leaf") for k in z) == 373, "checkpoint schema")
        history.append(z["days"])
        carbon.append(z["last.column.plant.carbon"][:12])
        for kind, payload in [("first", annual.row(c["dawn"], i)), ("last", c["dec"][i])]:
            s, errors = endpoints(year, kind, z, payload)
            states.append(s)
            if errors:
                failures.append(dict(year=year, role=kind, fields=errors))
    table = np.concatenate(history)
    chain.equal(table[:422], parent.read("daily")["days"], "prefix replay")
    comparison = summary(table, c["table"][: len(table)])
    count = samples + sum(v["count"] for v in states)
    n = over + sum(v["over"] for v in states)
    roots = sum(v["root_mask_changes"] for v in states)
    return (
        table,
        states,
        carbon,
        dict(
            platform="Explore / Explore CPU float64",
            through=m["through"],
            complete=m["complete_50"],
            step1=first,
            state_values=count,
            over=n,
            failed=failures,
            root_mask_changes=roots,
            worst_boundary=max(states, key=lambda v: v["scaled"]),
            daily=comparison,
            prefix_bitwise_days=422,
            repeated_january=57,
            annual_seals=len(history),
            fresh_control=m["years"].get("1963", {}).get("control"),
            terminal_full=table[-1, 2:4].tolist(),
            terminal_compact=c["table"][len(table) - 1, 2:4].tolist(),
        ),
    )


def study(archive, new):
    raw = Path(__file__).with_name("RECORDS.json").read_bytes()
    require(digest(raw) == OLD, "prefix index")
    old = json.loads(raw)
    baseline = json.loads(archive.read(WINTER / "review-01/report.json", REPORT))
    require(not baseline["release"] and baseline["index_sha256"] == OLD, "wrong first review")
    labels = ("study-full-cross", "column-cross", "follow-tail-cross", "column-natural", "follow-tail-natural")
    runs = review.load(archive, dict(old, runs={k: old["runs"][k] for k in labels}))
    parent, prefix, tail, base, control = [runs[k] for k in labels]
    prefix.match(parent)
    data, m, transfer = load_progress(archive, new, old)
    c, cm = longterm.integrity(prefix, tail)
    december = []

    def collect(year, parts):
        require(year == 1961 + len(december), "native stock calendar")
        december.append(parts)

    natural, nm = longterm.evaluate(base, control, observe_december=collect)
    natural["native_dec"] = december
    require(m["input"]["weather"][1:] == control.meta["input"]["weather"][1:], "late weather")
    c["reference"], states, c["native_dec"], match = measure(archive, data, m, parent, tail, c)
    scores = match["daily"]
    cost = review.cost(archive, dict(jobs={**old["jobs"], new["job"]: new["account"]}))
    paid = cost["jobs"][new["job"]]
    require(paid["state"] == "COMPLETED" and paid["exit"] == "0:0" and paid["cpus"] == 1, "scheduler")
    checks = dict(
        whole=match["complete"],
        unbound=bool(match["fresh_control"] and match["fresh_control"]["identical"]),
        overlap=baseline["runs"]["cross"]["observed_checks"],
        annual=not match["over"],
        root_mask=not match["root_mask_changes"],
        daily=scores["daily_ok"],
        carbon=scores["full_budget"]["all_ok"] and scores["compact_budget"]["all_ok"],
        compact=all(cm["checks"].values()),
    )
    rows = list(yearly(natural, c, m["through"]))
    breakdown, pools = compartments(natural, c)
    return (
        dict(
            evidence=new,
            transfer=transfer,
            original_index=OLD,
            original_report=REPORT,
            seals=archive.pins,
            site=windows.SITE,
            checks=checks,
            observed_checks=all(checks.values()),
            cold=match,
            weather_effect=effects(c, natural),
            long_response=long_response(natural, c) if match["complete"] else None,
            compartments=breakdown,
            original_rejections=cm["original_rejections"],
            compact_closure=cm["closure"],
            windows_control_checks=nm["checks"],
            days_equal_inputs_after_1961=365 * (m["through"] - 1961),
            cost=cost,
            native_timing={k: m[k] for k in ("prepared", "cold_s", "wall_s", "cpu_s", "rss_kib")},
            release=False,
            training=False,
            assimilation=False,
        ),
        rows,
        states,
        pools,
        list(late_windows(natural, c)) if match["complete"] else [],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact_outputs", type=Path)
    parser.add_argument("--write", help="New paired-NN folder under the winter campaign")
    args = parser.parse_args()
    archive = Records(args.compact_outputs.resolve(strict=True))
    require(archive.folder == ROOT, "untrusted output tree")
    new = json.loads(Path(__file__).with_name("ANCHOR.json").read_bytes())
    report, years, states, pools, late = study(archive, new)
    raw = review.encode(report)
    if args.write:
        require(re.fullmatch(r"paired-[0-9]{2}", args.write), "paired folder")
        folder = archive.folder / WINTER / args.write
        require(folder.resolve() == folder and folder.parent.is_dir(), "output path")
        folder.mkdir()
        with (folder / "report.json").open("xb") as handle:
            handle.write(raw)
        for name, rows in (("yearly", years), ("states", states), ("pools", pools), ("late", late)):
            if not rows:
                continue
            with (folder / (name + ".tsv")).open("x", encoding="utf8", newline="") as stream:
                w = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    print("SHA256", digest(raw), "through", report["cold"]["through"], report["checks"], "release=False")


if __name__ == "__main__":
    main()
