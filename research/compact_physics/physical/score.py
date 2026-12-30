"""Independent paper scores, annual endpoints, and separately labelled historical evidence."""

from collections import defaultdict

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

from ..global_validation import baseline, inventory, oracle
from ..renewal import records
from ..source_water.contract import CHANNELS
from .window_review import source

BOUNDARIES = "fef0db52279d9fe0f1b322632ba06d6d53e163eb270c27e37a882cf6daa6eb70"
HISTORY = "4097b325d7e4028ddff253c3c14f64246630d3ad6a1f4abf03850f1bc680cdc3"
INTERVALS = "7f523fe3562e3dc22024f5ba38a2dc072ef490dd0db32e3c57a2a9ca701266eb"
EVENTS = {
    "train": "74d82a10f74086241a732d894159f96c939b1635c6c01642c3f187f444598927",
    "test": "cb122635ff0674d54cc39f2f8f7066b33b151e966b4be95ee648ece35891b598",
}
STOCK = oracle.FIELDS[:2]


def previous(campaign, paper):
    """Old counts and first reasons are strata, never candidate calculations."""
    prior = campaign.parent
    first = {r["site"]: r for r in source(prior / "20261229-domain-audit/03-verified/boundaries-95.tsv", BOUNDARIES)}
    warnings = defaultdict(dict)
    for role, pin in EVENTS.items():
        for r in source(prior / f"20261230-source-water/assessment-01/{role}/events.tsv", pin):
            k, t = r["site"], int(r["k"])
            verify(t not in warnings[k] and paper[k][0] == role, "water group")
            warnings[k][t] = [float(r[name]) for name in CHANNELS]
    verify(len(first) == 95 and all(r["role"] == paper[k][0] for k, r in first.items()), "prior exits")
    verify(len(warnings) == 9 and sum(map(len, warnings.values())) == 85, "prior water scope")
    return first, dict(warnings)


def histories(old, paper):
    base = old / "review/history"
    ix = records.data(base / "index.json", HISTORY)
    data = {}
    verify(not ix["eligible_as_current"] and set(ix["roles"]) == {"train", "dev"}, "historical scope")
    for role, row in ix["roles"].items():
        fields = baseline.array(inventory.pinned(base / (role + ".npz"), row["pin"]))
        for i, key in enumerate(fields["site"]):
            k = str(key)
            verify(k not in data and role == paper[k][0], "history ownership")
            m, e = fields["means"][i], fields["ends"][i]
            gate = oracle.original_score(m, paper[k][1])
            verify(gate["passed"] == paper[k][3] and e.shape == (50, 2) and np.isfinite(e).all(), "C108 mismatch")
            data[k] = (m, e, gate)
    verify(len(data) == 519, "historical coverage")
    growth = defaultdict(list)
    seen = set()
    for r in source(old / "review/final/rebuilt-net.tsv", INTERVALS):
        k = r["site"]
        mark = (k, r["stock"], r["start"], r["stop"])
        verify(k in data and paper[k][0] == r["role"] and mark not in seen, "reconstruction identity")
        seen.add(mark)
        growth[k].append(r)
    return data, dict(growth)


def first_fields(means, ref):
    bad = np.abs(means - ref) > 1e-5 + 1e-3 * abs(ref)
    i = np.flatnonzero(bad.any(1))
    return ",".join(np.array(oracle.FIELDS)[bad[i[0]]]) if len(i) else ""


def curve(candidate, reference, *, offset=1961):
    """Signed endpoint changes over true stock intervals. No synthetic year 1960."""
    check = candidate.shape == reference.shape and candidate.ndim == 2 and candidate.shape[1] == 2
    verify(check and np.isfinite(candidate - reference).all() and len(candidate) == 2011 - offset, "stock coverage")
    result = {}
    for span in (0, 1, 5, 15, 49):
        if span >= len(candidate):
            continue
        key = "end" if not span else "g" + str(span)
        a, b = (v[span:] - v[:-span] if span else v for v in (candidate, reference))
        delta = a - b
        for j, f in enumerate(STOCK):
            d = delta[:, j]
            w = int(abs(d).argmax())
            result.update(
                {
                    key + "_" + f + "_" + name: v
                    for name, v in dict(
                        peak=abs(d[w]),
                        worst=offset + span + w,
                        final=d[-1],
                        sign_count=np.count_nonzero(np.sign(a[:, j]) != np.sign(b[:, j])),
                        final_sign=np.sign(a[-1, j]) != np.sign(b[-1, j]),
                    ).items()
                }
            )
    return result


def totals(key, role, means, ends, paper, official, historical=None):
    """Paper gate on means only. Two certified paper endpoints, not 50."""
    verify(ends.shape == (50, 2) and official.shape == (2, 2), "stock endpoints")
    score = oracle.original_score(means, paper)
    result = dict(
        paper=score["passed"],
        annual=score["annual"],
        series=score["series"],
        first=score["first"],
        first_fields=first_fields(means, paper),
    )
    for j, f in enumerate(oracle.FIELDS):
        for name in ("annual_by_field", "peak", "peak_signed", "year", "bias", "nrmse"):
            result[f + "_" + name] = score[name][j]
        result[f + "_mae"] = abs(means[:, j] - paper[:, j]).mean()
    for j, f in enumerate(STOCK):
        result[f + "_2010"] = ends[-1, j]
        result[f + "_paper_2010"] = official[-1, j]
        for span in (1, 5, 15, 49):
            result[f + "_gain" + str(span)] = ends[-1, j] - ends[-1 - span, j]
    result.update({"paper_" + k: v for k, v in curve(ends[-2:], official, offset=2009).items()})
    variants = []
    if historical is not None:
        verify(role in ("train", "dev"), "history role")
        m, e, g = historical
        fields = first_fields(m, paper)
        variants.append(
            dict(
                site=key,
                role=role,
                kind="C108",
                annual=g["annual"],
                series=g["series"],
                other_pass=g["passed"],
                candidate_pass=score["passed"],
                first=g["first"],
                first_fields=fields,
                same_first_year=g["first"] == score["first"] if g["first"] and score["first"] else None,
                same_first_fields=fields == result["first_fields"] if fields and result["first_fields"] else None,
                **curve(ends, e),
            )
        )
    return result, variants


def yearly(k, role, means, ends, paper, official, pair):
    for i in range(len(means)):
        r = dict(site=k, role=role, year=1961 + i)
        for j, f in enumerate(oracle.FIELDS):
            diff = means[i, j] - paper[i, j]
            r.update(
                {
                    f + "_mean": means[i, j],
                    f + "_paper": paper[i, j],
                    f + "_delta": diff,
                    f + "_within": abs(diff) <= 1e-5 + 1e-3 * abs(paper[i, j]),
                }
            )
            if pair:
                r[f + "_JAX"] = pair["full_means"][i][j]
            if j < 2:
                r[f + "_dec"] = ends[i, j]
                r[f + "_growth"] = None if not i else ends[i, j] - ends[i - 1, j]
                if i >= 48:
                    r[f + "_paper_dec"] = official[i - 48, j]
                if pair:
                    v = pair["full_ends"]
                    r[f + "_JAX_dec"] = v[i][j]
                    r[f + "_JAX_growth"] = None if not i else v[i][j] - v[i - 1][j]
        yield r


def auxiliary(ends, history, intervals, pair):
    for r in intervals:
        j = STOCK.index(r["stock"])
        a, b = int(r["start"]) - 1961, int(r["stop"]) - 1961
        verify(0 <= a < b < 50 and b - a == int(r["years"]), "supplement interval")
        v = float(r["reference"])
        item = {k: r[k] for k in ("site", "role", "stock", "years", "start", "stop", "origin", "reference")}
        for name, array in (
            ("compact", ends),
            ("C108", history[1]),
            ("JAX", np.asarray(pair["full_ends"]) if pair else None),
        ):
            if array is None:
                continue
            x = array[b, j] - array[a, j]
            item.update({name: x, name + "_delta": x - v, name + "_opposite": v * x < 0})
        yield item


def water(k, role, rows, past):
    actual = {}
    for r in rows:
        verify(r["k"] not in actual and r["reason"] in ("thin_snow", "mineral_bin_2", "mineral_bin_50"), "warning")
        actual[r["k"]] = r
    for t in sorted(set(actual) | set(past)):
        y, u = divmod(t - 1, 17520)
        d, j = divmod(u, 48)
        r = actual.get(t)
        verdict = (
            "absent"
            if r is None
            else "new"
            if t not in past
            else ("equal" if [r[g] for g in CHANNELS] == past[t] else "changed")
        )
        yield dict(
            site=k,
            role=role,
            k=t,
            year=1961 + y,
            day=d + 1,
            step=j + 1,
            old=verdict,
            **({n: x for n, x in r.items() if n != "k"} if r else {}),
        )


def condensed(key, role, pair, ends, score):
    gate = pair["full_paper"]
    end = np.array(pair["full_ends"])
    row = dict(
        site=key,
        role=role,
        source=pair["source"],
        columns=pair["columns"],
        platform=pair["platform"],
        digest=pair["reference"],
        native_annual=gate["annual"],
        native_series=gate["series"],
        native_paper=gate["passed"],
        compact_paper=score["paper"],
        matched=pair["matched"],
        native_first=gate["first"],
        compact_first=score["first"],
        **curve(ends, end),
    )
    if pair["columns"] == 6:
        return dict(row, partial_pass=pair["partial"]["all_six"])
    day = pair["daily"]
    state = pair["states"]
    weather = pair["first_weather_differences"]
    use = pair["use_budget"]
    return dict(
        row,
        weather_years=len(weather),
        weather_fields=",".join(sorted({name for v in weather.values() for name in v})),
        numeric=pair["numeric"],
        **pair["checks"],
        over_days=day["over_days"],
        zero_mismatch=day["zero_mismatch"],
        first_daily=day["first_failed_day"],
        daily_peak=day["max_abs"],
        npp_sign=pair["summary"]["sign_NPP"],
        sign_gpp=use["signs"],
        annual_values=state["values"],
        annual_over=state["over"],
        mask=state["mask"],
        stock_budget=use["biomass"],
        process_budget=use["processes"],
        **{"peak_" + name: v for name, v in day["by_field"].items()},
    )
