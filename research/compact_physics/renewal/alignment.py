"""Use the original gates on matched cold, first-midnight, December and daily records.

The site activity scan retains actual grid AE as pack.ae_ns. The old tile
debit is not used as a grid comparison. No cross-platform tolerance change.
"""

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import eco_handoff
from ..global_validation import oracle
from ..winter import annual, paired
from . import cohort, native_index, perturbed

EXTRA = "b5e25796147ff6f80bce24e34f9f416498a25828f784055212fa92a8052c7923"
KEYS = native_index.CASES + tuple(perturbed.PARENT)


def independent(key):
    if key in perturbed.PARENT:
        return perturbed.inspect(perturbed.BASE.parent / "vcmax-01", EXTRA, key)
    return native_index.read(perturbed.BASE, key, perturbed.TOKEN)


def check_origin(inputs, meta):
    verify(
        inputs["executed"] == meta["effective"]
        and inputs["date0"] == 715765.0
        and inputs["role"] == meta["role"]
        and inputs["role"] in ("train", "dev"),
        "deployment mismatch",
    )
    gaps = {}
    for a, b in zip(inputs["weather"], meta["source"], strict=True):
        verify(
            a["original_sha"] == b["forcing_sha256"] and a["year"] == b["year"] and a["co2"] == b["co2"],
            "annual assets",
        )
        diff = annual.meteorology(a, b)
        if diff:
            gaps[str(a["year"])] = diff
    return gaps


def by_stage(data, name):
    return {k.removeprefix(name + "."): v for k, v in data.items() if k.startswith(name + ".")}


def use_view(states):
    """Inputs to the original biomass/flux budget. Keep both thermal slots and phase fields in the scaled maximum."""
    years = {}
    for row in states:
        january = row["role"] == "first"
        part = "january" if january else "state"
        entry = years.setdefault(row["year"], {})
        verify(part not in entry and row["role"] in ("first", "last"), "annual endpoint")
        entry[part] = dict(
            absolute={(key if january else path): row["err_" + path] for key, (path, _) in eco_handoff.LIMITS.items()},
            max_scaled=row["scaled"],
        )
    verify(set(years) == set(range(1961, 2011)) and all(len(v) == 2 for v in years.values()), "endpoint coverage")
    return years


def leaf_flags(view):
    """Read the stored state, not an inferred live/dead flag or a predicted LAI."""
    carbon = view["column.plant.carbon"]
    leaf = carbon[:, 0]
    canopy = {k: view["column.plant." + k] for k in ("lai", "veget", "vcmax")}
    verify(
        carbon.shape == (len(leaf), 21)
        and all(a.shape == leaf.shape for a in canopy.values())
        and np.isfinite(leaf).all()
        and (leaf >= 0).all(),
        "leaf endpoints",
    )
    return dict(
        empty=leaf == 0,
        tiny=(leaf > 0) & (leaf < 1e-8),
        inactive=canopy["lai"] <= 0.01,
        no_area=canopy["veget"] == 0,
        no_vcmax=canopy["vcmax"] == 0,
        stock_without_cohorts=(leaf > 0) & (carbon[:, 17:].sum(1) == 0),
    )


def leaf_comparison(native, actual):
    left, right = map(leaf_flags, (native, actual))
    return {
        k: dict(
            native=int(a.sum()),
            compact=int(right[k].sum()),
            mismatch_years=(1961 + np.flatnonzero(a != right[k])).tolist(),
        )
        for k, a in left.items()
    }


def state_match(native, first, jan, dec, use_records=None):
    compare_first = dict(**by_stage(first, "step"), liquid=first["liquid"], frozen=first["ice"])
    cold = annual.pairs.state_score(annual.row(by_stage(native, "first"), 0), compare_first)
    verify(cold["samples"] == 413, "cold projection")
    failed = []
    if cold["beyond"]:
        failed.append(dict(year=1961, when="step", fields=cold["failed"]))
    count = cold["samples"]
    over = cold["beyond"]
    states = []
    leaf = {}
    for kind, view, which in (("jan", jan, "first"), ("dec", dec, "last")):
        source = by_stage(native, kind)
        leaf[kind] = leaf_comparison(source, view)
        for i in range(len(view["column.clock"])):
            ref = {which + "." + k: v[i] for k, v in source.items()}
            row, errors = paired.endpoints(1961 + i, which, ref, annual.row(view, i))
            if errors:
                failed.append(dict(year=1961 + i, when=kind, fields=errors))
            count += row["count"]
            over += row["over"]
            states.append(row)
    verify(count == 47113 and len(states) == 100, "annual endpoints")
    if use_records is not None:
        use_records["annual"] = use_view(states)
    carbon = dec["column.plant.carbon"]
    raw = native["dec.column.plant.carbon"]
    high = np.abs(carbon - raw)
    worst = np.unravel_index(high.argmax(), high.shape)
    events = []
    for tag, c1, c2 in (
        ("leaf_zero", raw[:, 0] == 0, carbon[:, 0] == 0),
        ("leaf_below_1e-8", raw[:, 0] < 1e-8, carbon[:, 0] < 1e-8),
        ("age_empty", raw[:, 17:].sum(1) == 0, carbon[:, 17:].sum(1) == 0),
        ("root_zero", raw[:, 5] == 0, carbon[:, 5] == 0),
    ):
        hits = np.flatnonzero(c1 != c2)
        if len(hits):
            events.append(dict(tag=tag, years=(1961 + hits).tolist()))
    return dict(
        values=count,
        over=over,
        origin=cold,
        worst=max(states, key=lambda r: r["scaled"]),
        failed=failed,
        mask=sum(v["root_mask_changes"] for v in states),
        state_events=events,
        leaf_endpoints=leaf,
        maximum={k: max(v["err_" + k] for v in states) for k in paired.KEPT},
        dec_stock_abs=high.max(0).tolist(),
        worst_stock=[int(1961 + worst[0]), int(worst[1])],
        ice_december_native=[v["year"] for v in states if v["role"] == "last" and v["gap_full"] > 0],
    )


def earliest(full, history):
    """First daily ten-field difference or GPP sign change, without attributing its cause."""
    observed = history["days"]
    over = np.any(abs(full - observed) > 1e-8, axis=1)
    sign = np.sign(full[:, 0]) != np.sign(observed[:, 0])
    which = np.flatnonzero(over | sign)
    if not len(which):
        return None
    i = int(which[0])
    return dict(
        year=1961 + i // 365,
        day=i % 365 + 1,
        end=(i + 1) * 48,
        sign_changed=bool(sign[i]),
        flux_or_stock_over=bool(over[i]),
        native=full[i].tolist(),
        compact=observed[i].tolist(),
        leaf_previous=float(history["carbon"][i - 1, 0]) if i else None,
        vegetation=float(history["vegetation"][i]),
        maintenance_uncut=bool(history["uncut"][i]),
    )


def pair(key, inputs, history, first, jan, dec, paper):
    meta, fields, full = independent(key)
    verify(meta["ledger"] == sha(full.tobytes()), "ledger signature")
    gaps = check_origin(inputs, meta)
    col = history["days"]
    np.testing.assert_allclose(col[0, 7], full[0, 7], rtol=0, atol=1e-12)
    compare = paired.summary(full, col)
    day = audit.ten(full, col)
    usage = dict(daily=day)
    state = state_match(fields, first, jan, dec, usage)
    budget = eco_handoff.budget(full, col, usage)
    growth = paired.growth(full, col)
    scientific = None if key in cohort.PERTURB else oracle.original_score(oracle.year_means(full), paper)
    checks = dict(
        daily=compare["daily_ok"] and day["passed"],
        annual=not state["over"],
        root_mask=not state["mask"],
        carbon=compare["full_budget"]["all_ok"] and compare["compact_budget"]["all_ok"],
    )
    return dict(
        platform=meta["platform"],
        compatibility=meta["compatibility"],
        reference=meta["pin"],
        first_weather_differences=gaps,
        calendar_match=not gaps,
        summary=compare,
        daily=day,
        states=state,
        checks=checks,
        numeric=all(checks.values()),
        matched=all(checks.values()) and not gaps,
        use_budget=budget,
        growth=growth,
        terminal_gap=(col[-1, 2:4] - full[-1, 2:4]).tolist(),
        first_difference=earliest(full, history),
        full_paper=scientific,
        release=False,
    ), full


def response(base, other):
    """Compare finite ±10% effects, not AD. Report direction separately from magnitude."""
    keys = ("AGB", "BGB")
    a, b = (z[364::365, 2:4] for z in (base, other))
    result = {}
    for i, key in enumerate(keys):
        x = a[:, i]
        y = b[:, i]
        d = y - x
        result[key] = dict(
            terminal=float(d[-1]),
            net15=float(d[-1] - d[-16]),
            net49=float(d[-1] - d[0]),
            annual_peak=float(abs(d).max()),
            growth_peak=float(abs(np.diff(d)).max()),
            up=int((d > 0).sum()),
            down=int((d < 0).sum()),
            last4=d[-4:].tolist(),
        )
    return result


def parameter_effect(key, base, delta):
    nb, nv = base["native"], delta["native"]
    cb, cv = base["compact"], delta["compact"]
    verify(key in cohort.PERTURB, "unregistered effect")
    for k in ("initial", "materials", "weather", "effective", "date0", "deck", "salinity", "tide", "arjv", "site"):
        verify(base["input"][k] == delta["input"][k], "conditioning " + k)
    p = base["input"]["parameters"].copy()
    p[0] *= cohort.PERTURB[key]
    verify(p == delta["input"]["parameters"], "not one change")
    q = (nv - nb)[364::365, 2:4]
    z = (cv - cb)[364::365, 2:4]
    masks = np.sign(q) != np.sign(z)
    growth = np.sign(np.diff(q, axis=0)) != np.sign(np.diff(z, axis=0))
    return dict(
        site=base["input"]["site"],
        case=key,
        multiplier=cohort.PERTURB[key],
        base=p[0] / cohort.PERTURB[key],
        input_vcmax25=p[0],
        native=response(nb, nv),
        compact=response(cb, cv),
        annual_response_peak_error=abs(q - z).max(0).tolist(),
        annual_sign_mismatch=masks.sum(0).tolist(),
        growth_sign_mismatch=growth.sum(0).tolist(),
        annual_mismatch_years=[(1961 + np.flatnonzero(masks[:, i])).tolist() for i in range(2)],
        terminal_error=(z[-1] - q[-1]).tolist(),
        net15_error=(z[-1] - z[-16] - q[-1] + q[-16]).tolist(),
        annual_growth_peak_error=abs(np.diff(q - z, axis=0)).max(0).tolist(),
        gradient=False,
        assimilation=False,
    )
