"""Join existing Compact closures to the observed Fortran and historical C108 first-failure years.

Diagnostic only. Each chain has its own predecessor. No reordering of gates,
integration, interpolation of half hours, or promotion to a 50-year reference.
"""

import argparse
import csv
import gzip
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import archive, baseline, evidence, history, ledger, paired_audit, synthesis
from . import inventory as inv

F = Path("outputs/reviews/main-physics-20261227/native-seven-early")
J = Path("outputs/reviews/main-physics-20261228/unresolved-68-and-reference")
PINS = {
    F / "verification/availability.csv": "602fd1abc81065b39bb481406530500cf7513e0375b3a3a889f25652b995ec8d",
    J / "reference/c108-paired-years.csv": "6ccd5bab22816af430dbd4e6d5769665ddd6b36a455c6000f9f5291b06671c66",
    J / "native/seven/daily.csv.gz": "5702613ab2958efec50ce0892ccf3a19cd1bea1184c5735587026be7f71710b2",
    J / "native/seven/selection.json": "59c3c633e2359886ca7bef79ea0deb1c35428349be64f6727a978c445d871d52",
}
KEYS = ("GPP", "NPP", "MR", "GR")
STOCK = ("AGB_close", "BGB_close")
FIRST = paired_audit.first_index


def read_csv(raw):
    return list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))


def authorize(row, site):
    y = int(row["year"])
    first = 17520 * (y - 1961)
    verify(
        row["site"] == site
        and row["role"] == "train"
        and row["training_authorized"] == "0"
        and row["purpose"] == "physical diagnostic only"
        and row["physics"] == history.TREE
        and row["origin"] == "own C108 historical cold trajectory from 1961, no intervention"
        and row["interval_sec"] == "1800"
        and int(row["kfirst"]) == first + 1
        and int(row["klast"]) == first + 17520
        and row["daily_days"] == "365",
        "reference scope or clock",
    )
    return y


def native(root, r, j, matched, texture):
    s, y = r["site"], int(r["year"])
    source = F / "observed" / s / str(y) / "obs.npz"
    verify(
        (F / r["arrays"]) == source == Path(j["reference_B"])
        and r["arrays_sha"] == j["reference_B_sha256"]
        and (F / r["daily"]) == F / "daily" / s / "daily.csv"
        and len(matched) == 365,
        "native source",
    )
    obs = read_csv(inv.pinned(root / F / r["daily"], r["daily_sha"]))
    verify(
        len(obs) == 365 and all(all(x[k] == v for k, v in row.items()) for x, row in zip(matched, obs, strict=True)),
        "Fortran daily readback",
    )
    k = np.arange(1, 17521) + (y - 1961) * 17520
    verify(
        all(
            x["site"] == s
            and int(x["year"]) == y
            and int(x["day"]) == i + 1
            and int(x["k"]) == int(x["k_end"]) == k[i * 48 + 47]
            and int(x["k_first"]) == k[i * 48]
            for i, x in enumerate(matched)
        ),
        "observation clock",
    )
    f = np.array([[float(x[t + "_F"]) for t in (*KEYS, *STOCK)] for x in matched])
    old = np.array([[float(x[t + "_J"]) for t in KEYS] for x in matched])
    np.testing.assert_array_equal(f[-1, 4:], [float(r[t + "_end"]) for t in synthesis.STOCK])
    with np.load(io.BytesIO(inv.pinned(root / source, r["arrays_sha"])), allow_pickle=False) as z:
        for name in ("RS_DIFF_IN", "RS_DIFF_OUT", "RS_ROOT_IN", "RS_ROOT_OUT", "RS_HY_OUT"):
            np.testing.assert_array_equal(z[name + "__k"], k)
        np.testing.assert_array_equal(z["MR_DAY_END__k"], k[47::48])
        verify(
            np.all(z["RS_ROOT_IN__njsc"] == texture)
            and np.all(z["RS_ROOT_IN__jst"] == 4)
            and np.all(z["RS_ROOT_IN__min_sechiba"] == 1e-8)
            and np.all(z["RS_DIFF_IN__veget_max"] == 1),
            "physical branch",
        )
        hum = z["RS_DIFF_IN__humrel"]
        short = z["RS_DIFF_IN__swdown"]
        roots = z["RS_ROOT_OUT__nroot"]
        np.testing.assert_array_equal(z["RS_HY_OUT__humrel"][:-1], hum[1:])
        np.testing.assert_array_equal(roots[:-1], z["RS_ROOT_IN__nroot"][1:])
        np.testing.assert_allclose(z["RS_DIFF_OUT__gpp"].reshape(365, 48).sum(1), f[:, 0], rtol=0, atol=1e-12)
        for n, tag in enumerate(("gpp_daily", "npp", "resp_maint", "resp_growth")):
            np.testing.assert_array_equal(z["MR_DAY_END__" + tag], f[:, n])
        return dict(
            clock=k[47::48],
            f=f,
            old=old,
            roots=roots[47::48],
            water=z["RS_ROOT_IN__mc"][47::48],
            count=((hum > 1e-8) & (short > 1e-8)).reshape(365, 48).sum(1),
            reserve=z["MR_NPP_TAX_OUT__biomass"][:, 7],
        )


def observed(batch, record, name, y):
    """Read one checked Compact member without accessing any unsupported or other station."""
    s = record["site"]
    path = batch / "seals" / (name + ".tar")
    match = archive.META.fullmatch(path.name)
    verify(
        match
        and match[1] == record["job"]
        and record["role"] == match[2] == "train"
        and record["host"] == "Linux"
        and record["scope"] == "census"
        and record["status"] == "completed",
        "Compact scope",
    )
    span = slice((y - 1961) * 365, (y - 1960) * 365)
    with tarfile.open(path, "r:") as t:
        raw = t.extractfile("train/" + s + "/evidence.zip").read()
    verify(sha(raw) == record["pin"], "Compact pin")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        arrays = baseline.array(z.read("plain/daily.npz"))
        daily = arrays["obs"][span][:, [0, 1, 4, 5, 2, 3]]
        np.testing.assert_array_equal(daily[:, [4, 5, 0, 1]].mean(0), record["means"][y - 1961])
        np.testing.assert_array_equal(daily[-1, 4:], record["ends"][y - 1961])
        roots = arrays["roots"][span]
        np.testing.assert_array_equal((roots > 0).sum(1), arrays["ledger.active_roots"][span])
        return dict(
            clock=arrays["clock"][span],
            c=daily,
            count=arrays["ledger.water_available"][span],
            water=arrays["moisture"][span],
            roots=roots,
        )


def summarize(day, hours, trial, f, old):
    """Describe sign and gate coincidence separately. No attribution or causal substitution."""
    for x in (trial, f, old):
        verify(x.ndim == 2 and len(x) == len(day) > 0 and x.shape[1] >= 4 and np.isfinite(x).all(), "bad daily inputs")
        verify(abs(x[:, 0] - x[:, 1] - x[:, 2] - x[:, 3]).max() < 1e-8, "NPP closure")
    a, b = hours
    for slots in (a, b):
        verify(slots.shape == (len(day),) and np.isin(slots, np.arange(49)).all(), "half-hour count")
    diff = trial - f
    split = (trial[:, 0] > 0) != (f[:, 0] > 0)
    other = (old[:, 0] > 0) != (f[:, 0] > 0)
    gate = (a > 0) != (b > 0)
    stats = dict(
        days=len(day),
        first_cf=FIRST((abs(diff[:, :2]) > 1e-8).any(1)),
        first_c108_f=FIRST((abs(old[:, :2] - f[:, :2]) > 1e-8).any(1)),
        first_c_c108=FIRST((abs(trial[:, :2] - old[:, :2]) > 1e-8).any(1)),
        first_count=FIRST(a != b),
        first_split=FIRST(split),
        count_changed=int((a != b).sum()),
        gate_changed=int(gate.sum()),
        split=int(split.sum()),
        zero_mismatch=int(((trial[:, 0] == 0) != (f[:, 0] == 0)).sum()),
        negative=int(((trial[:, 0] < 0) | (f[:, 0] < 0)).sum()),
        shared=int((split & other).sum()),
        compact_only=int((split & ~other).sum()),
        historical_only=int((~split & other).sum()),
        split_and_gate=int((split & gate).sum()),
        c_positive=int((split & (trial[:, 0] > 0)).sum()),
        f_positive=int((split & (f[:, 0] > 0)).sum()),
        c_gate_other=int(((trial[:, 0] > 0) != (a > 0)).sum()),
        f_gate_other=int(((f[:, 0] > 0) != (b > 0)).sum()),
        abs_npp=float(abs(diff[:, 1]).sum()),
        total_npp=float(diff[:, 1].sum()),
        split_abs_npp=float(abs(diff[split, 1]).sum()),
        split_signed_npp=float(diff[split, 1].sum()),
        remaining_abs_npp=float(abs(diff[~split, 1]).sum()),
        split_abs_mr=float(abs(diff[split, 2]).sum()),
        split_abs_npp_plus_mr=float(abs(diff[split, 1] + diff[split, 2]).sum()),
        peak_gpp=float(abs(diff[:, 0]).max()),
        peak_npp=float(abs(diff[:, 1]).max()),
    )
    return stats, split, other


def detail(s, y, c, f):
    np.testing.assert_array_equal(c["clock"], f["clock"])
    trial, ref, old = c["c"], f["f"], f["old"]
    hours = c["count"], f["count"]
    stats, split, other = summarize(c["clock"], hours, trial, ref, old)
    change = (c["roots"] > 0) != (f["roots"] > 0)
    verify(
        change.shape == c["water"].shape == f["water"].shape == (365, 11)
        and all(np.isfinite(x[k]).all() for x in (c, f) for k in ("roots", "water"))
        and np.isfinite(f["reserve"]).all(),
        "soil alignment or nonfinite records",
    )
    delta = {key: abs(c[key] - f[key]).max(1) for key in ("roots", "water")}
    stats.update(
        root_set_days=int(change.any(1).sum()),
        split_single_root_both=int((split & ((c["roots"] > 0).sum(1) == 1) & ((f["roots"] > 0).sum(1) == 1)).sum()),
        max_root_gap=float(delta["roots"].max()),
        max_water_gap=float(delta["water"].max()),
        day1_water_gap=float(delta["water"][0]),
        end_AGB=float(trial[-1, 4] - ref[-1, 4]),
        end_BGB=float(trial[-1, 5] - ref[-1, 5]),
    )
    events = []
    for i in range(365):
        entry = dict(
            site=s,
            year=y,
            day=i + 1,
            k=int(c["clock"][i]),
            c_split=bool(split[i]),
            c108_split=bool(other[i]),
            c_slots=int(c["count"][i]),
            f_slots=int(f["count"][i]),
            c_end_roots=int((c["roots"][i] > 0).sum()),
            f_end_roots=int((f["roots"][i] > 0).sum()),
            support_changed=bool(change[i].any()),
            f_reserve_before_floor=float(f["reserve"][i]),
            max_end_root_gap=float(delta["roots"][i]),
            max_end_water_gap=float(delta["water"][i]),
            previous_end_water_gap=float(delta["water"][i - 1]) if i else None,
        )
        for label, x in (("compact", trial), ("fortran", ref), ("C108", old)):
            entry.update({label + "_" + k: float(v) for k, v in zip((*KEYS, *STOCK)[: x.shape[1]], x[i], strict=True)})
        events.append(entry)
    return stats, events


def run(root, batch, dest):
    raw = {k.name: inv.pinned(root / k, v) for k, v in PINS.items()}
    origins = {x["site"]: x for x in read_csv(raw["availability.csv"])}
    index = read_csv(raw["c108-paired-years.csv"])
    selection = json.loads(raw["selection.json"])["cases"]
    days = read_csv(gzip.decompress(raw["daily.csv.gz"]))
    plan = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))["sites"]
    screen = json.loads(inv.pinned(batch / "review/screen-01.json", inv.SCREEN))
    items, links = evidence.read_all(batch)
    verify(
        len(index) == len(origins) == 7 and len(days) == 7 * 365 and origins.keys() == {x["site"] for x in index},
        "coverage",
    )
    prev = synthesis.history_arrays(batch)
    summary = []
    rows = []
    missing = {}
    for j in index:
        s = j["site"]
        y = authorize(j, s)
        meta = origins[s]
        verify(
            plan[s]["isolation"] == "train"
            and int(meta["year"]) == y == selection[s]["year"]
            and j["daily_sha256"] == selection[s]["daily_C108"]
            and meta["daily_sha"] == selection[s]["daily_B"],
            "role and inputs",
        )
        if s not in items:
            verify(s == "071.0-117.0" and "first_snow" in screen[s], "not checked")
            missing[s] = "forcing_excluded"
            continue
        r = items[s]
        if r["status"] != "completed":
            verify(s == "231.0-115.0" and r["status"] == "physical_exit", "unknown exclusion")
            missing[s] = r["stop"]["reason"]
            continue
        f = native(root, meta, j, [x for x in days if x["site"] == s], plan[s]["njsc"])
        c = observed(batch, r, links[s], y)
        np.testing.assert_allclose(f["old"][:, :2].mean(0), prev[s][1][y - 1961, 2:], atol=1e-12, rtol=0)
        stats, out = detail(s, y, c, f)
        rows.extend(out)
        summary.append(
            dict(
                site=s,
                year=y,
                first_compact_paper_failure=r["paper"]["first"],
                **stats,
                receipt=r["pin"],
                member=links[s],
                original=meta["arrays_sha"],
                daily=j["daily_sha256"],
            )
        )
    verify(len(rows) == 5 * 365 and len(summary) == 5 and len(missing) == 2, "year scope")
    dest.mkdir(exist_ok=True)
    totals = {
        k: sum(x[k] for x in summary)
        for k in (
            "days",
            "split",
            "zero_mismatch",
            "negative",
            "shared",
            "compact_only",
            "historical_only",
            "split_and_gate",
            "count_changed",
            "gate_changed",
            "c_positive",
            "f_positive",
            "root_set_days",
            "split_single_root_both",
            "c_gate_other",
            "f_gate_other",
            "abs_npp",
            "split_abs_npp",
            "split_abs_mr",
            "split_abs_npp_plus_mr",
            "total_npp",
            "split_signed_npp",
            "remaining_abs_npp",
        )
    }
    pins = {}
    for file, tab in (
        ("years", summary),
        ("days", rows),
        ("events", [r for r in rows if r["c_split"] or r["c108_split"]]),
    ):
        pins[file] = evidence.write_once(dest / (file + ".tsv"), ledger.table(tab))
    report = dict(
        plan=inv.PLAN,
        candidate=inv.RC,
        inputs={str(k.as_posix()): v for k, v in PINS.items()},
        files=pins,
        excluded=missing,
        totals=totals,
        training=False,
        release=False,
        same_initial_state=False,
        full_period_comparison=False,
    )
    print(evidence.write_once(dest / "onset.json", ledger.dump(report)), totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "batch", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.root, a.batch, a.dest)
