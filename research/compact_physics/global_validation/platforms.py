"""Independent checks on Windows physical inputs, six earlier screens and three negative days.

No Hybrid result and no network checkpoint. A Windows Compact weather archive
can corroborate the annual fingerprint of full JAX, not certify its unstored
intervals. All cases here are approved training-role stations.
"""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import baseline, compare, drivers, evidence, identity, ledger, oracle, references
from . import inventory as inv

PIN = "17e3e928efb9be12d8adf2b52ba03b7204abb042a0808beddb79e1ed826b76eb"
OLD = "5ca4fafa94d839a22323e503ffb3c9ef5e284c5cf19ebfd58c14d3a5fdf79c20"

WINDOWS = {
    "177.0-095.0": "08df733d92021c84b881f1de3629e93d5a93e2d7d2e9de4f7a0a0908cd68e524",
    "221.0-087.0": "a5fc15149a7be79b96fafa01641c8a2329068a22cd64858793b89ea8e655788b",
    "281.0-087.0": "83162affc78585c146f33653d7bb874932934437d924df3ac4f75df8d659ae56",
    "281.0-089.0": "ef5b786932895f0aa80799dbfda00c65bd1664bc0624401e6c10fb54af41654d",
    "297.0-089.0": "2aa75e96bf1e419ae8d287fd8f3a05956fd07b5f41b00eaac9f748f11c22f5fb",
    "319.0-073.0": "9fcfcd6ddcf242b9647bdd4c63e6825f866f63445ce1cf6beeb9c09dddd9a89d",
    "323.0-083.0": "b83f1ee6ebece154b59e2eaf4960357e1c17e13055dc8d2f8e1ef658e3a42ae3",
}


def screens(root, plan):
    path = root / inv.ROOT / "20261228-compact-supply/sample-01/fourteen.tsv"
    rows = {
        v["site"]: v
        for v in csv.DictReader(inv.pinned(path, OLD).decode().splitlines(), delimiter="\t")
        if v["earlier"]
    }
    verify(len(rows) == 6 and not (rows.keys() & WINDOWS.keys()), "old six")
    for s in [*rows, *WINDOWS]:
        item = plan["sites"][s]
        verify(item["isolation"] == "train" and not item["reuse"], "training inputs")
    return rows


def prior_path(root, origins, s, old):
    if old:
        d = root / old["input_source"]
        verify(d == root / identity.INPUTS / s / "input-01", "physical inputs")
        return d, old["input_report"]
    d = (root / origins[s]["folder"].replace("\\", "/")).parent / "input-01"
    verify(d.parent.name == s and d.is_relative_to(root / "outputs/research/monthly_coarse_graining"), "native point")
    return d, WINDOWS[s]


def origin(a, b):
    verify(len(a) == len(b) == 136 and a.keys() == b.keys(), "origin layout")
    result = {}
    for k in sorted(a):
        x, y = a[k], b[k]
        verify(x.shape == y.shape and x.dtype == y.dtype, "static dimensions")
        if x.tobytes() != y.tobytes():
            delta = np.abs(x.astype(float) - y.astype(float))
            verify(np.isfinite(delta).all(), "cold values")
            result[k] = dict(total=int(x.size), changed=int(np.count_nonzero(delta)), peak=float(delta.max()))
    return result


def weather(folder, earlier, current):
    """Split 5-year blocks back into the exact arrays hashed by drivers.prepare."""
    identity.clock(earlier)
    identity.clock(current)
    full = []
    for y in range(1965, 2011, 5):
        b = earlier["blocks"][str(y)]
        verify((b["first"], b["last"]) == (y - 4, y), "year block")
        inputs = {
            mode: baseline.array(inv.pinned(folder / (mode + "-" + str(y) + ".npz"), b[mode]))
            for mode in ("raw", "half")
        }
        for i in range(5):
            yr = y - 4 + i
            sl = slice(365 * i, 365 * (i + 1))
            left, right = earlier["years"][yr - 1961], current["years"][yr - 1961]
            verify(
                all(left[k] == right[k] for k in ("first", "last", "days", "year", "co2", "forcing_sha256")), "forcing"
            )
            a, b = left["first_forcing"], right["first_forcing"]
            verify(a.keys() == b.keys(), "first day")
            fp = " ".join(sorted(k for k in a if a[k] != b[k]))
            raw = {k: v[sl] for k, v in inputs["raw"].items()}
            half = {k: (v if k in ("tide_height", "salinity") else v[sl]) for k, v in inputs["half"].items()}
            verify(drivers.arrays_sha(raw) == right["raw_hash"], "source columns")
            verify(
                all(
                    sha(np.ascontiguousarray(half[k][0]).tobytes()) == a[k]
                    for k in a
                    if k not in ("tide_height", "salinity")
                ),
                "interpolated fields",
            )
            digest = drivers.arrays_sha(half)
            full.append(
                dict(
                    site=current["site"],
                    year=yr,
                    raw_matches=True,
                    first_diff=fp,
                    half_matches=digest == right["half_hash"],
                    windows_half=digest,
                    linux_half=right["half_hash"],
                )
            )
    return full


def first_case(curve, k, obs, detail):
    verify(1 <= k <= 876000 and k % 48 == 0 and k == int(curve["old_clock"]), "event clock")
    j = k // 48 - 1
    year = 1961 + j // 365
    doy = 1 + j % 365
    verify((int(curve["old_year"]), int(curve["old_doy"])) == (year, doy), "old date")
    g, n, ag, bg, m, growth = obs["obs"][j]
    return dict(
        site=curve["site"],
        year=year,
        doy=doy,
        clock=k,
        old_warm_gpp=float(curve["old_gpp"]),
        old_warm_npp=float(curve["old_npp"]),
        old_warm_leaf=float(curve["old_leaf"]),
        gpp=float(g),
        npp=float(n),
        resp_maint=float(m),
        resp_growth=float(growth),
        AGB=float(ag),
        BGB=float(bg),
        leaf=float(detail["leaf"][j]),
        root=float(detail["root"][j]),
        available=float(obs["carbon.available_carbon"][j]),
        negative_steps=int(detail["negative_intervals"][j]),
        carbon_error=float(obs["carbon.balance"][j]),
        npp_error=float(g - m - growth - n),
        valid=bool(obs["carbon.valid"][j]),
    )


def prior_screen(root, prior, report, record):
    s = prior["site"]
    prev = inv.checked(root / inv.ROOT / "20261227-atlas-recovery" / prior["earlier"], prior["earlier_pin"])
    a = prev["sites"][s]
    verify(
        prev["physics"] == references.ENGINE
        and a["identity"] == prior["identity"]
        and a["input"] == prior["input_report"]
        and a["through"] == 2010
        and a["forward_completed"]
        and not prev["training_ready"],
        "earlier screen",
    )
    x = np.array([a["years"][str(y)]["stocks"] for y in oracle.YEARS])
    np.testing.assert_array_equal(x[-1], [float(prior[k]) for k in ("AGB", "BGB")])
    data = dict(
        site=s,
        screen=prior["earlier"],
        commit=prev["commit"],
        pin=prior["earlier_pin"],
        prior_negative=a["negative_gpp"],
        prior_zero=a["zero_gpp"],
        prior_AGB=float(x[-1, 0]),
        prior_BGB=float(x[-1, 1]),
        current_status=record["status"],
    )
    if record["status"] != "completed":
        return data
    y = np.array(record["ends"])
    np.testing.assert_array_equal(y, np.array(report["metrics"]["endpoints"]))
    diff = y - x
    data.update(
        negative=record["neg"],
        zero=record["zero"],
        same_negative=a["negative_gpp"] == record["neg"],
        signed=report["signed"]["passed"],
        paper=record["paper"]["passed"],
        control=record["passed_checks"],
    )
    for i, k in enumerate(("AGB", "BGB")):
        data.update(
            {
                k: float(y[-1, i]),
                "end_difference_" + k: float(diff[-1, i]),
                "max_difference_" + k: float(abs(diff[:, i]).max()),
                "max_growth_difference_" + k: float(abs(np.diff(diff[:, i])).max()),
                "net15_difference_" + k: float(diff[-1, i] - diff[34, i]),
            }
        )
    return data


def verified(batch):
    d = batch / "review/platforms-01"
    info = json.loads(inv.pinned(d / "platforms.json", PIN))
    verify(
        info["plan"] == inv.PLAN
        and info["identity"] == identity.PIN
        and not info["partial"]
        and not info["training"]
        and not info["shared_trajectory"],
        "diagnostic scope",
    )
    sheets = {}
    for k, pin in info["files"].items():
        raw = inv.pinned(d / (k + ".tsv"), pin)
        sheets[k] = list(csv.DictReader(raw.decode().splitlines(), delimiter="\t"))
    cohort = {r["site"]: r for r in sheets["inputs"]}
    verify(
        len(cohort) == 13
        and set(cohort) == set(info["sites"])
        and len(sheets["annual-inputs"]) == 650
        and set(WINDOWS) == {s for s, x in cohort.items() if x["comparison"] == "inputs_only"},
        "cross-platform evidence",
    )
    for s, r in cohort.items():
        rows = [x for x in sheets["annual-inputs"] if x["site"] == s]
        verify(
            [int(x["year"]) for x in rows] == list(oracle.YEARS)
            and all(x["raw_matches"] == "True" for x in rows)
            and sum(x["half_matches"] == "False" for x in rows) == int(r["whole_half_changed_years"]),
            "window years",
        )
    return cohort


def run(root, batch, dest, partial=False):
    plan, origins, _ = references.read(root, batch)
    flags = identity.verified(batch)
    select = screens(root, plan)
    items, links = evidence.read_all(batch)
    sites = sorted({*select, *WINDOWS} & items.keys())
    verify(partial or len(sites) == 13, "missing receipt")
    out = []
    raw = []
    known = []
    negative = []
    with zipfile.ZipFile(io.BytesIO(inv.pinned(batch / "deploy/kit-01/decks.zip", plan["decks"]))) as decks:
        for s, r, z in identity.members(batch, plan["sites"], sites, items, links):
            earlier = select.get(s)
            row = plan["sites"][s]
            d, pin = prior_path(root, origins, s, earlier)
            src = inv.checked(d, pin)
            verify(
                src["stage"] == "input"
                and src["physics"] == references.ENGINE
                and src["site"] == s
                and src["effective"] == r["effective"] == references.arm(src["paper"], row)
                and src["njsc"] == r["njsc"] == row["njsc"]
                and src["forcing_indices"] == r["forcing_indices"]
                and src["initial_clock"] == 0,
                "historical physical input",
            )
            references.effective(inv.pinned(d / "used_run.def", src["paper"]["deck"]), decks.read(s + ".def"))
            a = baseline.array(inv.pinned(d / "initial.npz", src["initial"]))
            b = baseline.array(z.read("initial.npz"))
            differences = origin(a, b)
            v = weather(d, src, r)
            first = sum(bool(o["first_diff"]) for o in v)
            if not earlier:
                meta, _ = baseline.native(batch, row)
                verify(
                    compare.driver_match(row, meta, src)["first_day"] and first == flags[s]["failed_years"],
                    "native january corroboration",
                )
            else:
                verify(earlier["initial"] == src["initial"] and earlier["deck"] == src["paper"]["deck"], "early inputs")
                known.append(prior_screen(root, earlier, r, items[s]))
                if earlier["old_clock"] and items[s]["status"] == "completed":
                    obs = baseline.array(z.read("plain/daily.npz"))
                    detail = baseline.array(z.read("derived.npz"))
                    e = first_case(earlier, int(earlier["old_clock"]), obs, detail)
                    totals = r["signed"]["totals"]
                    e.update(
                        negative_days=r["signed"]["counts"]["negative_gpp"],
                        all_negative_debit=totals["negative_day_reserve_debit_gC"],
                        all_negative_credit=totals["negative_day_credit_gC"],
                    )
                    negative.append(e)
            raw.extend(v)
            out.append(
                dict(
                    site=s,
                    comparison="screen" if earlier else "inputs_only",
                    windows_input=pin,
                    linux_record=items[s]["pin"],
                    same_source_years=sum(o["raw_matches"] for o in v),
                    first_day_changed_years=first,
                    whole_half_changed_years=sum(not o["half_matches"] for o in v),
                    changed_initial=" ".join(differences),
                    changed_values=sum(x["changed"] for x in differences.values()),
                    max_static_delta=max((x["peak"] for x in differences.values()), default=0.0),
                    initial_details=json.dumps(differences, sort_keys=True),
                )
            )
    verify(len(out) == len(sites) and len(raw) == len(sites) * 50, "coverage")
    dest.mkdir(exist_ok=True)
    paths = {}
    for name, data in (("inputs", out), ("annual-inputs", raw), ("earlier", known), ("negative-days", negative)):
        if data:
            paths[name] = evidence.write_once(
                dest / (name + ".tsv"), ledger.table(sorted(data, key=lambda t: t["site"]))
            )
    receipt = dict(
        plan=inv.PLAN,
        prior=OLD,
        identity=identity.PIN,
        files=paths,
        sites=sites,
        partial=partial,
        training=False,
        shared_trajectory=False,
    )
    print(evidence.write_once(dest / "platforms.json", ledger.dump(receipt)))
    for r in out:
        print(
            r["site"],
            r["first_day_changed_years"],
            r["whole_half_changed_years"],
            r["changed_initial"],
            r["max_static_delta"],
        )
    for r in known:
        print(r["site"], r.get("negative"), r.get("zero"), r.get("max_difference_AGB"), r.get("max_difference_BGB"))
    for e in negative:
        print(e)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "batch", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.root, a.batch, a.dest)
