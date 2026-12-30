"""Check the 073.0-115.0 soil-table event and the 50-year comparison offline.

The recorded bands describe two neighbouring coefficient selections. Reusing a
different row while holding the water profile fixed is a local calculation.
Only the single-node change was propagated through the full model.
"""

import csv
import hashlib
import json
from collections import Counter
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRICS = ("AGB", "BGB", "GPP", "NPP")


def require(test, message):
    if not test:
        raise ValueError(message)


def local_update(event, run, row):
    """Reconstruct hydrol.f90 lines 5953–5991 and 8147–8198 in source order."""
    x = run["mc"]
    b = row["b"]
    dt = event["dt_days"]
    require(event["root_sink"] == event["ice"] == 0 and event["drain"] == 1, "scope")
    require(dt == 1.0 / 48 and all(len(a) == 11 for a in [x, *row.values()]), "geometry")
    ep, fp, gp = (row[name] for name in ("ep", "fp", "gp"))
    rhs = []
    for j in range(11):
        if j == 0:
            water = fp[0] * x[0] + gp[0] * x[1] - run["flux"]
            flow = -(b[0] + b[1])
        else:
            water = ep[j] * x[j - 1] + fp[j] * x[j]
            if j == 10:
                flow = b[9] + b[10] * (1 - 2 * event["drain"])
            else:
                water += gp[j] * x[j + 1]
                flow = b[j - 1] - b[j + 1]
        rhs.append(water + flow * (dt / 2))

    e, f, g = (row[name] for name in ("e", "f", "g1"))
    pivot = f[0]
    out = [rhs[0] / pivot]
    gamma = [0.0]
    for j in range(1, 11):
        gamma.append(g[j - 1] / pivot)
        pivot = f[j] - e[j] * gamma[j]
        out.append((rhs[j] - e[j] * out[-1]) / pivot)
    for j in reversed(range(10)):
        out[j] -= gamma[j + 1] * out[j + 1]

    # Only node 11 needs the residual-water correction on these six inputs.
    m, dz = event["residual"], event["depth_step_mm"]
    require(min(out[:10]) > m > out[10], "unexpected dry nodes")
    before = out[10]
    excess = m - before
    out[10] += excess
    out[9] -= excess * dz[10] / (dz[9] + dz[10])
    require(min(out) >= m, "remaining redistribution")
    return out, before


def event_test(data):
    require((data["site"], data["k"], data["tile"], data["pft"]) == ("073.0-115.0", 79317, 4, 14), "event")
    c = data["controls"]
    require(c["Z"]["compiled"] == c["W"]["compiled"] != c["Z"]["pilot"], "formal program keys")
    require(c["Z"]["compiled"] != c["W"]["pilot"], "pilot record")
    require(set(data["rows"]) == {"10", "11"}, "coefficient pairs")
    require(c["C108"]["unchanged_annual"] == 28 * c["C108"]["compared_years"] == 1288, "controls")
    require(c["C108"]["arrays_per_year"] == 369 and c["C108"]["day_values"] == 24 * 365, "control coverage")
    f, z, w = (data["runs"][a] for a in "FZW")
    for name in ("Z", "W"):
        first, second = c[name]["calls"]
        require(first["k"] == 70129 and first["original"] == first["issued"], "early identity")
        require(second["k"] == data["k"] and second["original"] == [z["mc"][6]] * 2, "intervention step")
        require(second["issued"] == [data["runs"][name]["mc"][6]] * 2, "liquid and total")
    require([i + 1 for i in range(11) if z["mc"][i] != w["mc"][i]] == [data["node"]] == [7], "one node")
    require(w["mc"][6] == f["mc"][6] and w["flux"] == z["flux"], "fixed forcing")
    dz = data["depth_step_mm"]
    change = (w["mc"][6] - z["mc"][6]) * (dz[6] + dz[7]) / 2
    require(isclose(change, data["volume_change_mm"], rel_tol=1e-14), "pulse size")
    lo, hi = data["residual"], data["saturation"]
    require((lo, hi) == (0.065, 0.41), "mineral thresholds")
    for name, expected in zip("FZW", (10, 11, 10), strict=True):
        run = data["runs"][name]
        used = [lo + max(x - lo, 0) for x in run["mc"]]
        index = [min(50, max(1, int(1 + 50 * (x - lo) / (hi - lo)))) for x in used]
        require(index == run["bin"] and index[6] == expected, "lookup")
        for label, row in data["rows"].items():
            update, bottom = local_update(data, run, row)
            check = run["replay"][label]
            require(bottom == check["n11_raw"] and update[9] == check["n10_corrected"], "bottom node")
            require(update[6] == check["n7"] == check["C108_n7"], "matched-input replay")
            if int(label) == expected:
                require(update[6] == run["measured"][6], "recorded node 7")
                require(max(abs(a - b) for a, b in zip(update, run["measured"], strict=True)) < 2e-15, "profile")
    row_change = abs(z["replay"]["10"]["n7"] - z["measured"][6])
    fixed_row = abs(w["replay"]["11"]["n7"] - z["measured"][6])
    require(row_change > 5e-5 and fixed_row < 1.2e-8, "row versus moisture")
    steps = data["clock_write_read"]
    require([s["k"] for s in steps] == list(range(79317, 79327)), "adjacent records")
    for prev, after in zip(steps, steps[1:]):
        for a in "Fzw":
            require(prev[a + "_write"] == after[a + "_read"], "supply handoff")
    changes = {v: next(s["k"] for s in steps if s["z_" + v] != s["w_" + v]) for v in ["write", "read", "gpp", "trans"]}
    require(list(changes.values()) == [79317, 79318, 79322, 79324], "first responses")
    return dict(delta_mm=change, row_effect=row_change, fixed_row_effect=fixed_row, first=changes)


def scores(data, rows):
    full = {}
    counts = Counter()
    for row in rows:
        key = (int(row["year"]), row["metric"])
        old, trial, limit = (float(row[name]) for name in ("C108_minus_F", "trial_minus_F", "limit"))
        require(key not in full and limit >= 1e-5 and all(map(isfinite, (old, trial, limit))), "annual input")
        require(key[0] >= 1965 or old == trial, "common prefix")
        full[key] = (old, trial, limit)
        counts[(abs(old) > limit, abs(trial) > limit)] += 1
    require(set(full) == {(y, m) for y in range(1961, 2011) for m in METRICS}, "year coverage")
    require(counts == {(True, False): 146, (False, False): 54}, "annual outcomes")
    result = {}
    for metric in METRICS:
        ys = [full[y, metric] for y in range(1961, 2011)]
        ref = [(r[2] - 1e-5) / 0.001 for r in ys]
        norm = data["reference_norms"][metric]
        require(isclose(fsum(ref), norm["abs_sum"], rel_tol=1e-13), "reference sum")
        require(isclose(fsum(v * v for v in ref), norm["squares"], rel_tol=1e-13), "reference squares")
        result[metric] = {}
        for i, name in enumerate(["original", "trial"]):
            errors = [row[i] for row in ys]
            bias = fsum(errors) / norm["abs_sum"]
            rmse = sqrt(fsum(x * x for x in errors) / norm["squares"])
            require((max(abs(bias), rmse) <= 0.001) == (i == 1), "full series")
            result[metric][name] = dict(outside=sum(abs(row[i]) > row[2] for row in ys), bias=bias, nrmse=rmse)
    passes = data["annual_diagnostic_passes"]
    require(all(len(v) == 50 and all(0 <= n <= 28 for n in v) for v in passes.values()), "diagnostic counts")
    totals = {k: sum(a) for k, a in passes.items()}
    require(totals == dict(original=267, trial=1400), "diagnostic totals")
    return dict(series=result, restored=counts[True, False], kept=counts[False, False], diagnostic_totals=totals)


def main():
    for suffix, expected in (
        ("event.json", "0838dcc6b70a73feee6a277fc100852358ab8c32ba2aaa9e716f82fe84fd1d1f"),
        ("deltas.csv", "0f177e65d449ad3b2ff0fb26e9b02dbbf3846101d020ba82318b4be40ab64011"),
    ):
        data = (HERE / ("pft14_073_" + suffix)).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == expected, suffix)
    event = json.loads((HERE / "pft14_073_event.json").read_text(encoding="utf-8"))
    result = event_test(event)
    with (HERE / "pft14_073_deltas.csv").open(encoding="utf-8", newline="") as f:
        result.update(scores(event, csv.DictReader(f)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
