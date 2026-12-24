"""Read the seven strict D3 M96 interventions and close the late stock ledgers."""

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

INPUTS = {
    "three-sites-01": "21e1f4c8cdf9510533d9c2fe5e496e386e7a625a8d7cc4c1f8972a5c3f6c4d75",
    "panel-01": "001c073a6a47349f88828c24145e823c1b5a8dc3026992151dbdd1f49f011cc2",
}
HERE = Path("outputs/research/monthly_coarse_graining/growth_a9103e80")
ARMS = ("zero", "temperature", "moisture", "moisture_roots", "supply", "qsurf", "all")
OBS = "GPP NPP AGB BGB resp_maint resp_growth".split()
PROCESS = (
    "humrel daylight_without_supply qsurf growth shumdiag_root stempdiag_root support active gs_sum "
    "limit_water limit_nitrogen resource live death turnover balance"
).split()
MISSING = {("227.0-081.0", "moisture"): 835872, ("319.0-073.0", "qsurf"): 525408}
LATE = 35 * 365
N = 50 * 365
CONVERSION = .02  # g C m-2 -> Mg dry matter ha-1, excluding fruit and reserve


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(file, pin):
    require(digest(file) == pin, str(file))
    return json.loads(file.read_text(encoding="utf8"))


def audit(obs, proc):
    """Audit the daily post-establishment ledger, independent of the saved residual."""
    require(obs.shape == (N, 6) and proc.shape == (N, 16), "daily shape")
    require(np.isfinite(obs).all() and np.isfinite(proc).all(), "non-finite value")
    gpp, npp, agb, bgb, rm, rg = obs.T
    live, dead, turnover, balance = proc[:, 12:].T
    hidden = live - (agb + bgb) / CONVERSION
    require(np.min(gpp) >= 0 and np.min(live) > 0 and np.min(hidden) > -1e-8, "inadmissible stock or GPP")
    diagnostics = {
        "npp": float(np.max(abs(gpp - rm - rg - npp))),
        "post_seed": float(np.max(abs(np.diff(live) - (npp - dead - turnover)[1:]))),
        "balance": float(np.max(abs(balance))),
    }
    require(max(diagnostics.values()) <= 1e-8, "daily carbon ledger")
    return diagnostics


def split_rm(live, rm, ref_live, ref_rm):
    """Exact symmetric split. Inputs are day-opening live mass and actual respiration."""
    require(np.min(live) > 0 and np.min(ref_live) > 0, "nonpositive opening live stock")
    rate, ref_rate = rm / live, ref_rm / ref_live
    mass_part = (rate + ref_rate) * (live - ref_live) / 2
    rate_part = (live + ref_live) * (rate - ref_rate) / 2
    require(np.max(abs(mass_part + rate_part - (rm - ref_rm))) < 1e-9, "respiration split")
    return mass_part, rate_part


def compare(actual, reference):
    """Signed conditional contrast, per-year average fluxes and 15-year cumulative gains."""
    obs, proc = actual
    ref, truth = reference
    a, b = obs - ref, proc - truth
    late = slice(LATE, None)
    y = a[364::365]
    o = {k: float(a[late, i].sum() / 15) for i, k in enumerate(OBS) if i not in (2, 3)}
    for i, k in enumerate(("AGB", "BGB"), 2):
        o[k + "_mae"] = float(abs(y[35:, i]).mean())
        o[k + "_1995"] = float(y[34, i])
        o[k + "_gain"] = float(y[-1, i] - y[34, i])
        o[k + "_2010"] = float(y[-1, i])
    for i, k in enumerate(PROCESS[:12]):
        o[k] = float(b[late, i].mean())
    for i, k in ((13, "death"), (14, "turnover")):
        o[k] = float(b[late, i].sum() / 15)
    mass, rate = split_rm(proc[LATE - 1:-1, 12], obs[late, 4], truth[LATE - 1:-1, 12], ref[late, 4])
    o["rm_mass"], o["rm_rate"] = float(mass.sum() / 15), float(rate.sum() / 15)
    hidden = b[:, 12] - (a[:, 2] + a[:, 3]) / CONVERSION
    o["fruit_reserve_gain"] = float((hidden[-1] - hidden[LATE - 1]) / 15)
    o["biomass_retained"] = (o["AGB_gain"] + o["BGB_gain"]) / (15 * CONVERSION)
    reconstructed = o["NPP"] - o["death"] - o["turnover"] - o["fruit_reserve_gain"]
    o["ledger_residual"] = abs(o["biomass_retained"] - reconstructed)
    require(o["ledger_residual"] < 1e-8, "retained biomass")
    o["day1_max"] = float(np.max(abs(a[0])))
    for i, k in enumerate(OBS):
        o["day2_" + k] = float(a[1, i])
    for i in (0, 2, 4, 5, 11):
        o["day2_" + PROCESS[i]] = float(b[1, i])
    return o


def paired(rows):
    """For each arm, compare the same sites to their own autonomous controls."""
    baseline = {r["site"]: r for r in rows if r["arm"] == "zero"}
    for group in ("selected", "others", "pooled"):
        for arm in ARMS[1:]:
            rr = [r for r in rows if r["arm"] == arm and group in ("pooled", r["group"])]
            require(bool(rr), "empty arm")
            for key in (
                *OBS[:2], *OBS[4:], "rm_mass", "rm_rate", "death", "turnover", "fruit_reserve_gain",
                "biomass_retained", "AGB_mae", "BGB_mae", "AGB_gain", "BGB_gain", "AGB_2010", "BGB_2010",
                "stempdiag_root", "shumdiag_root", "humrel", "growth", "resource", "qsurf",
            ):
                before = np.array([abs(baseline[r["site"]][key]) for r in rr])
                after = np.array([abs(r[key]) for r in rr])
                diff = before - after
                leave = (diff.sum() - diff) / (len(rr) - 1)
                yield dict(group=group, arm=arm, metric=key, sites=len(rr), zero=before.mean(),
                           changed=after.mean(), improvement=diff.mean(), median_improvement=np.median(diff),
                           n_better=int((diff > 1e-9).sum()), n_worse=int((diff < -1e-9).sum()),
                           min_leave=leave.min(), max_leave=leave.max())


def collect(folder, info):
    rows, changes, selected = [], [], []
    failed = {}
    seen = set()
    for name, pin in INPUTS.items():
        src = folder / name
        run = read(src / "run.json", pin)
        require(run["process"] == PROCESS and run["obs"] == OBS, "column order")
        three = name.startswith("three-")
        sites = run["runs"] if three else run["completed"]
        require(len(sites) == (3 if three else 63), "wrong population")
        for site, meta in sites.items():
            require(site not in seen, "duplicate site")
            seen.add(site)
            rec = meta if three else read(src / site / "run.json", meta)
            require(rec["site"] == site, "site mismatch")
            file = src / site / "daily.npz"
            require(digest(file) == rec["daily"], str(file))
            status = rec["modes"]["strict"] if three else rec["arms"]
            with np.load(file, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["clock"], np.arange(1, N + 1) * 48)
                for arm in ("physical", *ARMS):
                    tag = ("strict_" if three and arm != "physical" else "") + arm
                    if arm != "physical" and status[arm]["last_clock"] is None:
                        require(tag + "_obs" not in z and tag + "_process" not in z, "failed arm archived")
                        failed[site, arm] = status[arm]["first_invalid_carbon_clock"]
                        continue
                    if arm != "physical":
                        require(status[arm]["last_clock"] == 876000, "truncated")
                    data = z[tag + "_obs"], z[tag + "_process"]
                    for key, value in audit(*data).items():
                        info[key] = max(value, info.get(key, 0.))
                    if three:
                        for j, v in enumerate(data[0][364::365], 1961):
                            selected.append(dict(site=site, arm=arm, year=j, AGB=v[2], BGB=v[3]))
                    if arm == "physical":
                        ref = data
                        continue
                    if arm == "zero":
                        base = data
                    labels = dict(group="selected" if three else "others", site=site, arm=arm)
                    rows.append({**labels, **compare(data, ref)})
                    if arm != "zero":
                        changes.append({**labels, **compare(data, base)})
    require(failed == MISSING and len(rows) == 460 and len(changes) == 394, "strict coverage")
    info.update(stations=len(seen), included=len(rows), failures=[
        dict(site=s, arm=a, clock=c) for (s, a), c in sorted(failed.items())
    ], late_max=max(r["ledger_residual"] for r in rows + changes))
    return dict(errors=rows, changes=changes, paired=list(paired(rows)), selected=selected)


def main(args):
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    start = perf_counter()
    info = dict(inputs=INPUTS, script=digest(Path(__file__)), python=sys.version, numpy=np.__version__,
                platform=platform.platform(), cmd=sys.orig_argv, files={})
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in collect(args.root / HERE / "swap", info).items():
        file = output / (name + ".tsv")
        with file.open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        info["files"][name] = dict(rows=len(rows), sha256=digest(file))
    info["elapsed_s"] = perf_counter() - start
    target = output / "run.json"
    target.write_bytes((json.dumps(info, indent=2, allow_nan=False) + "\n").encode())
    print(digest(target), info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    main(p.parse_args())
