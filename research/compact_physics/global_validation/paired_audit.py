"""Read the 65 frozen independent matches, never compute a new trajectory.

Daily moisture and root diagnostics are Compact end-of-day observations. They
place events in time but cannot determine which implementation diverged first
within a half hour. Annual and boundary summaries retain their own clocks.
"""

import argparse
import gzip
import io
import json
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import archive, baseline, evidence, ledger, oracle, routes, synthesis
from . import inventory as inv


def entries(root, batch, pop, items, links):
    for s, record, d, pair in baseline.history(root, pop):
        verify(
            items[s]["scope"] in ("readiness", "eight") and items[s]["seed"] == record["runs"]["plain"]["amount"],
            "prior run",
        )
        yield s, d, pair
    groups = defaultdict(set)
    for s, row in pop["sites"].items():
        if row["reference"] and not row["reuse"]:
            verify(row["isolation"] in ("train", "dev") and s in items, "unavailable independent record")
            if items[s]["status"] == "completed":
                groups[links[s]].add(s)
    for name, sites in sorted(groups.items()):
        path = batch / "seals" / (name + ".tar")
        job, role, _ = archive.META.fullmatch(path.name).groups()
        verify(job in (evidence.INITIAL, evidence.RECOVERY) and role in ("train", "dev"), "archive role")
        archive.transported(batch, path)
        with tarfile.open(path, "r:") as f:
            chunks = archive.contents(f, role)
            for s in sorted(sites):
                record = items[s]
                verify(record["job"] == job and record["role"] == role, "run identity")
                raw = f.extractfile(chunks[s]["evidence.zip"]).read()
                verify(sha(raw) == record["pin"], "wrong member")
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    d = baseline.array(z.read("plain/daily.npz"))
                j = inv.pinned(batch / "review/checked" / (s + ".json.gz"), record["detail"])
                yield s, d, json.loads(gzip.decompress(j))


def boundary_groups(pair):
    """Same number of half hours per year. Include phase checks at each existing instant."""
    phase = pair["phase_states"]
    if "origin" in pair:
        yield 1, "origin", pair["origin"]["step1"]
        yield 1, "phase_origin", phase["step1"]
        yield 48, "first_day", pair["origin"]["day1"]
    for i, y in enumerate(oracle.YEARS):
        x = pair["annual"][str(y)]
        if "january" in x:
            yield 17520 * i + 48, "jan", x["january"]
            yield 17520 * i + 48, "phase_jan", phase["jan-" + str(y)]
        yield 17520 * (i + 1), "dec", x["state"]
        yield 17520 * (i + 1), "phase_dec", phase[str(y)]


def states(s, record, pair):
    q = record["match"]
    groups = list(boundary_groups(pair))
    complete = q["strict"] is not None
    verify(len(groups) == (203 if complete else 100), "group coverage")
    counts = Counter()
    details = []
    result = {
        "site": s,
        "records": len(groups),
        "samples": 0,
        "failed_groups": 0,
        "first_k": None,
        "first_group": None,
        "first_worst": None,
    }
    for k, name, z in groups:
        failed = z["failed"]
        above = z["beyond"]
        verify(
            above == sum(v["beyond"] for v in failed.values())
            and z["fields"] == len(z["absolute"])
            and (z["max_scaled"] > 1) == (above > 0),
            "state counts",
        )
        counts[name] += above
        result["samples"] += z["samples"]
        if k in (613200, 613248):
            result[name + "_at_handoff"] = above
        if not above:
            continue
        result["failed_groups"] += 1
        if result["first_k"] is None:
            result.update(first_k=k, first_group=name, first_worst=z["worst"])
        for field, x in sorted(failed.items()):
            details.append(
                dict(
                    site=s,
                    role=record["role"],
                    k=k,
                    year=routes.when(k)["year"],
                    group=name,
                    field=field,
                    size=x["size"],
                    n=x["beyond"],
                    max_abs=x["max_abs"],
                    max_scaled=x["max_scaled"],
                )
            )
    verify(
        counts["dec"] == q["dec_bad"]
        and counts["jan"] == (q["jan_bad"] or 0)
        and counts["first_day"] + counts["origin"] == (q["origin_bad"] or 0)
        and sum(counts[k] for k in counts if k.startswith("phase_")) == q["phase_bad"],
        "state agreement",
    )
    k, name, z = max(groups, key=lambda t: t[-1]["max_scaled"])
    result.update(
        beyond=sum(counts.values()), worst_k=k, worst_group=name, worst_field=z["worst"], max_scaled=z["max_scaled"]
    )
    if complete:
        verify(q["strict"] == (not result["beyond"] and q["daily"]["passed"]), "strict decision")
    return result, details


def first_index(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) + 1 if len(indices) else None


def describe_day(s, t, why, d, native, candidate):
    i = t - 1
    n = native.shape[1]
    x = candidate[i, :n] - native[i]
    clock = routes.when(48 * t)
    fields = synthesis.DAILY[:n]
    item = dict(
        site=s,
        at=why,
        index=t,
        **clock,
        peak=fields[int(np.argmax(abs(x)))],
        water_light_slots=int(d["ledger.water_available"][i]),
        end_positive_layers=int(d["ledger.active_roots"][i]),
        prior_water_light_slots=int(d["ledger.water_available"][i - 1]) if i else None,
        prior_end_positive_layers=int(d["ledger.active_roots"][i - 1]) if i else None,
        heat_min=float(d["ledger.heat_min"][i]),
        maintenance_uncut=bool(d["carbon.maintenance_uncut"][i]),
        balance=float(d["carbon.balance"][i]),
    )
    for j, name in enumerate(fields):
        item["compact_" + name] = float(candidate[i, j])
        item["full_" + name] = float(native[i, j])
        item["delta_" + name] = float(x[j])
    return item


def daily(s, record, d, native):
    y = cold.ledger(d, record["seed"])
    n = native.shape[1]
    x = y[:, :n] - native
    verify(native.shape == (18250, n) and n in (6, 10) and np.isfinite(x).all(), "daily inputs")
    np.testing.assert_array_equal(d["clock"], np.arange(1, 18251) * 48)
    m = record["match"]
    mask = (y[:, 0] == 0) != (native[:, 0] == 0)
    sign = np.sign(y[:, 0]) != np.sign(native[:, 0])
    positive = (y[:, 0] > 0) != (native[:, 0] > 0)
    excess = (abs(x) > 1.0e-8).any(1)
    failed = mask | excess
    days = m["daily"]
    verify(
        int(mask.sum()) == days["zero_mismatch"]
        and int(sign.sum()) == m["signs"]
        and first_index(mask) == m["first_zero"]
        and first_index(failed) == days["first_failed_day"]
        and int(excess.sum()) == days["over_days"]
        and (not failed.any()) == days["passed"],
        "independent gate count",
    )
    np.testing.assert_array_equal(abs(x).max(0), [days["by_field"][k] for k in synthesis.DAILY[:n]])
    events = []
    windows = {}
    for label, t in (
        ("first_gate", first_index(failed)),
        ("first_zero", first_index(mask)),
        ("first_sign", first_index(sign)),
        ("first_gpp", first_index(abs(x[:, 0]) > 1e-8)),
        ("first_stock", first_index((abs(x[:, 2:4]) > 1e-8).any(1))),
        ("first_maintenance", first_index(abs(x[:, 4]) > 1e-8)),
    ):
        if t:
            windows.setdefault(t, []).append(label)
    for t in sorted(windows):
        events.append(describe_day(s, t, "+".join(windows[t]), d, native, y))
    wet = d["ledger.water_available"] > 0
    roots = d["ledger.active_roots"]
    verify(np.all((roots >= 0) & (roots <= 11)), "root layers")
    change = np.r_[False, wet[1:] != wet[:-1]]
    crossed = np.r_[False, roots[1:] != roots[:-1]]
    hot = abs(x[:, 4]) > 1.0e-8
    a = y[:, 0]
    b = native[:, 0]
    before = np.arange(len(mask)) < (first_index(mask) - 1 if mask.any() else len(mask))
    row = dict(
        site=s,
        role=record["role"],
        scope=record["scope"],
        n=n,
        paired=ledger.research(record),
        zero=int(mask.sum()),
        sign=int(sign.sum()),
        positive_mask=int(positive.sum()),
        n_zeros_compact=int((a == 0).sum()),
        n_zeros_full=int((b == 0).sum()),
        neg_compact=int((a < 0).sum()),
        neg_full=int((b < 0).sum()),
        zero_compact_only=int(((a == 0) & mask).sum()),
        zero_full_only=int(((b == 0) & mask).sum()),
        first_zero=first_index(mask),
        first_daily=first_index(failed),
        first_gpp=first_index(abs(x[:, 0]) > 1e-8),
        first_stock=first_index((abs(x[:, 2:4]) > 1e-8).any(1)),
        first_maintenance=first_index(hot),
        zero_dry=int((~wet & mask).sum()),
        zero_dry_switch=int((change & mask).sum()),
        zero_compact_wet=int(((a == 0) & mask & wet).sum()),
        zero_full_dry=int(((b == 0) & mask & ~wet).sum()),
        gated_slots_but_zero=int(((a == 0) & wet).sum()),
        no_slot_but_nonzero=int(((a != 0) & ~wet).sum()),
        pre_zero_excess=int((excess & before).sum()) if mask.any() else None,
        pre_zero_maintenance=int((hot & before).sum()) if mask.any() else None,
        pre_zero_peak_stock=float(abs(x[before, 2:4]).max()) if mask.any() and before.any() else None,
        same_mask_excess=int((excess & ~mask).sum()),
        zero_root_change=int((crossed & mask).sum()),
        zero_maintenance=int((mask & hot).sum()),
        max_maintenance_on_zero=float(abs(x[mask, 4]).max()) if mask.any() else None,
        same_gpp_sign_on_largest_maint=bool(not sign[np.argmax(abs(x[:, 4]))]),
        lost_gate=int(failed.sum()),
        numeric=int(excess.sum()),
        mask_only=int((mask & ~excess).sum()),
        dry_count=int((~wet).sum()),
        dry_change=int(change.sum()),
        roots_change=int(crossed.sum()),
    )
    verify(
        (row["dry_count"], row["roots_change"], row["dry_change"])
        == (record["dry_days"], record["root_switches"], record["dry_flips"]),
        "daily dry audit",
    )
    if n == 10:
        # Net live-carbon difference accumulated over the last 15 years. This is a
        # temporal partition of stock changes, not attribution to either mechanism.
        k = 35 * 365
        changes = np.diff(x[k - 1 :, 6])
        row.update(
            net15_live=float(x[-1, 6] - x[k - 1, 6]),
            net15_live_same_positive_gate=float(changes[~positive[k:]].sum()),
            net15_live_different_positive_gate=float(changes[positive[k:]].sum()),
        )
        np.testing.assert_allclose(
            row["net15_live"],
            row["net15_live_same_positive_gate"] + row["net15_live_different_positive_gate"],
            atol=1.0e-9,
            rtol=0,
        )
    return row, events


def run(root, batch, dest):
    dest.mkdir(exist_ok=True)
    plan = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))
    items, links = evidence.read_all(batch)
    target = {s for s, r in plan["sites"].items() if r["reference"]}
    verify(len(target) == 65 and target <= items.keys(), "pending references")
    combined = {}
    detail = []
    times = []
    for s, d, pair in entries(root, batch, plan, items, links):
        r = items[s]
        verify(s not in combined and r["role"] != "test" and s in target, "comparison scope")
        meta, native = baseline.native(batch, plan["sites"][s])
        report, bad = states(s, r, pair)
        z, events = daily(s, r, d, native)
        report.update(z, trial=r["pin"], baseline=meta["daily"])
        combined[s] = report
        detail.extend(bad)
        times.extend(events)
    verify(set(combined) == {s for s in target if items[s]["status"] == "completed"}, "pair coverage")
    cases = [combined[s] for s in sorted(combined)]
    full = [r for r in cases if r["n"] == 10]
    totals = {
        k: sum(x[k] for x in full)
        for k in (
            "samples",
            "failed_groups",
            "beyond",
            "zero",
            "sign",
            "positive_mask",
            "n_zeros_compact",
            "n_zeros_full",
            "neg_compact",
            "neg_full",
            "zero_compact_only",
            "zero_full_only",
            "zero_dry",
            "zero_dry_switch",
            "zero_root_change",
            "zero_maintenance",
            "zero_compact_wet",
            "zero_full_dry",
            "gated_slots_but_zero",
            "no_slot_but_nonzero",
            "same_mask_excess",
            "lost_gate",
            "numeric",
            "mask_only",
            "dec_at_handoff",
            "phase_dec_at_handoff",
            "jan_at_handoff",
            "phase_jan_at_handoff",
        )
    }
    joint = Counter()
    for r in full:
        dec = r["dec_at_handoff"] + r["phase_dec_at_handoff"]
        jan = r["jan_at_handoff"] + r["phase_jan_at_handoff"]
        joint[f"dec95={bool(dec)}/jan96={bool(jan)}"] += 1
    zero_sites = [r for r in full if r["zero"]]
    timing = dict(
        sites=len(zero_sites),
        before=sum(r["first_daily"] < r["first_zero"] for r in zero_sites),
        stock_before=sum(r["first_stock"] is not None and r["first_stock"] < r["first_zero"] for r in zero_sites),
        same=sum(r["first_daily"] == r["first_zero"] for r in zero_sites),
        before_over_days=sum(r["pre_zero_excess"] for r in zero_sites),
        sign_only_days=sum(r["sign"] - r["zero"] for r in full),
    )
    scope = dict(
        first_zero_timing=timing,
        sites=len(target),
        matched=len(cases),
        ten=len(full),
        decision=dict(Counter(r["paired"] for r in cases)),
        totals=totals,
        by_crossing=dict(joint),
        not_integrated=sorted(target - set(combined)),
        training=False,
        release=False,
        plan=inv.PLAN,
        files={},
    )
    for name, rows in (
        ("paired.tsv", cases),
        ("first-events.tsv", sorted(times, key=lambda r: (r["site"], r["index"]))),
        ("state-excess.tsv", sorted(detail, key=lambda r: (r["site"], r["k"], r["group"], r["field"]))),
    ):
        scope["files"][name] = evidence.write_once(dest / name, ledger.table(rows))
    p = evidence.write_once(dest / "events.json", ledger.dump(scope))
    print("matched", p, scope)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "batch", "dest"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    run(args.root, args.batch, args.dest)
