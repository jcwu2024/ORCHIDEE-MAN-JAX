"""Pair one autonomous output with the independent year chain. Never advance either model."""

import pickle
from collections import Counter

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import verify

from .. import domain, eco_handoff
from .. import phase_pair as phase
from . import baseline, oracle, references
from . import inventory as inv


def driver_match(row, meta, r):
    verify(
        meta["site"] == r["site"] == row["site"] and meta["effective"] == r["effective"], "different effective inputs"
    )
    diffs = {}
    if meta["schema"] == "7d":
        return dict(first_day=None, years=None, deck=None, same_source=None)
    for x, y in zip(r["years"], meta["source"], strict=True):
        verify(all(x[k] == y[k] for k in ("year", "co2", "forcing_sha256")), "different annual forcing")
        a, b = x["first_forcing"], y["first_forcing"]
        verify(a.keys() == b.keys(), "weather fields")
        changed = sorted(k for k in a if a[k] != b[k])
        if changed:
            diffs[str(x["year"])] = changed
    return dict(same_source=True, years=diffs, first_day=not diffs, deck=meta["compatibility"])


def checked_december(state, daily, i, compact):
    domain.phase_extent(
        daily["ledger.heat_min"][365 * i : 365 * (i + 1)], state["column.fast.thermal.ptn"], state["frozen"], 1961 + i
    )
    verify(int(state["column.clock"]) == 17520 * (i + 1), "compact December")
    np.testing.assert_allclose(audit.stocks(state), compact[365 * (i + 1) - 1, 2:4], atol=1e-8, rtol=0)


def full_pair(root, row, origins, meta, native, r, daily, candidate, load):
    path, ref = references.resolve(root, row, origins)
    verify(ref["years"] == meta["years"], "native pins")
    paper = ref["job"]["paper"] if "job" in ref else ref["paper"]
    weather = dict(paper=paper, njsc=row["njsc"], effective=meta["effective"], date0=r["date0"], years=meta["source"])
    before = "-"
    stock = 0.0
    extra = {}
    annual = {}
    for i, y in enumerate(oracle.YEARS):
        key = str(y)
        folder = path / key
        pin = ref["years"][key]
        info, days, jan, dec = pairs.native_year(folder, y, weather, pin, before, stock)
        np.testing.assert_array_equal(days, native[i * 365 : i * 365 + 365])
        before, stock = pin, days[-1, 6]

        def profile(name, pin, n):
            return phase.profiles(pairs.checkpoint(folder, name, pin, i * 17520 + n, n - 1, info["njsc"]))

        if i == 0:
            step = load("step1")
            first = load("day1")
            fast = {k.removeprefix("fast."): v for k, v in step.items() if k.startswith("fast.")}
            origin = pairs.origin(folder, info, weather, dict(step1=fast, day1=phase.column_only(first)), jan)
            extra["step1"] = pairs.state_score(
                profile("step1", info["cold"]["first_half_hour_sha"], 1), phase.phase_only(step)
            )
        state = load(key)
        checked_december(state, daily, i, candidate)
        dawn = load("jan-" + key)
        extra["jan-" + key] = pairs.state_score(profile("day1", info["first_sha"], 48), phase.phase_only(dawn))
        extra[key] = pairs.state_score(profile("final", info["final"], 17520), phase.phase_only(state))
        base = pairs.january(jan)
        handoff = {k: (dawn[k] if k in dawn else daily[k][365 * i]) for k in base}
        x = pairs.state_score(base, handoff)
        projection, ae = pairs.projection(
            dec, audit.carried(phase.column_only(state)), r["runs"]["plain"]["years"][key]["bare"]
        )
        z = pairs.state_score(dec, projection)
        score = audit.ten(days, candidate[365 * i : 365 * (i + 1)])
        annual[key] = dict(
            pin=pin, january=x, state=z, ae=ae, daily=score, passed=not (z["beyond"] or x["beyond"]) and score["passed"]
        )
    np.testing.assert_allclose(native[0, 7], r["seed_gC"], atol=1e-12, rtol=0)
    invalid = [int(y) for y, a in annual.items() if not a["passed"]]
    total = audit.ten(native, candidate)
    verify(len(extra) == 101 and len(annual) == 50, "boundaries")
    matched = total["passed"] and not invalid and not any(origin[k]["beyond"] for k in ("step1", "day1"))
    return dict(
        origin=origin,
        phase_states=extra,
        phase_beyond=sum(i["beyond"] for i in extra.values()),
        annual=annual,
        daily=total,
        invalid_years=invalid,
        passed=bool(matched and r["control"]["passed"] and r["control"]["bits_different"] == 0),
    )


def six_fields(native, compact):
    verify(
        native.ndim == compact.ndim == 2
        and len(native) == len(compact) > 0
        and native.shape[1] == 6
        and compact.shape[1] >= 6
        and np.isfinite(native).all()
        and np.isfinite(compact).all(),
        "six-field shape or values",
    )
    x = abs(compact[:, :6] - native)
    mask = (compact[:, 0] == 0) != (native[:, 0] == 0)
    over = (x > 1.0e-8).any(1)
    bad = np.flatnonzero(mask | over)
    return dict(
        days=len(x),
        max_abs=float(x.max()),
        by_field=dict(zip(("GPP", "NPP", "AGB", "BGB", "resp_maint", "resp_growth"), x.max(0).tolist(), strict=True)),
        over_days=int(over.sum()),
        zero_mismatch=int(mask.sum()),
        first_failed_day=int(bad[0] + 1) if len(bad) else None,
        passed=not len(bad),
        extreme_day=int(np.argmax(x.max(1))) + 1,
    )


def partial(root, row, meta, native, r, daily, candidate, load):
    """The two main 7-day runs have six physical fields and 50 December states, no dawn packet."""
    verify(
        meta["schema"] == "7d" and row["isolation"] == "dev" and row["site"] in ("089.0-109.0", "261.0-097.0"),
        "7d scope",
    )
    parent = root / inv.MAIN_REF / "development" / row["site"] / "ck"
    extra = {}
    annual = {}
    for i, rec in enumerate(meta["years"]):
        y = 1961 + i
        key = str(y)
        buf = inv.pinned(parent / f"paper_driver_{y}_year_end_state.pkl", rec["state"])
        state = pickle.loads(buf)["state"]
        verify(
            state.tstep == 17519 and int(state.source_clock_runtime.last_applied_istp) == rec["k"] == (i + 1) * 17520,
            "7d checkpoint",
        )
        np.testing.assert_array_equal(
            np.ravel(state.fields_by_component["hydrol_previous_step_state"]["njsc"]), [row["njsc"]]
        )
        dec = audit.packet_fields(state)
        np.testing.assert_allclose(audit.stocks(dec), native[365 * (i + 1) - 1, 2:4], atol=1e-10, rtol=0)
        fields = load(key)
        checked_december(fields, daily, i, candidate)
        extra[key] = pairs.state_score(phase.profiles(state), phase.phase_only(fields))
        trial, ae = pairs.projection(
            dec, audit.carried(phase.column_only(fields)), r["runs"]["plain"]["years"][key]["bare"]
        )
        score = pairs.state_score(dec, trial)
        annual[key] = dict(state=score, ae=ae, pin=rec["state"])
    return dict(
        phase_beyond=sum(i["beyond"] for i in extra.values()),
        phase_states=extra,
        annual=annual,
        daily=six_fields(native, candidate),
        passed=None,
    )


def summarize(native, candidate, pair):
    total = pair["daily"]
    complete = native.shape[1] == 10
    verify(total == (audit.ten(native, candidate) if complete else six_fields(native, candidate)), "daily replay")
    annual = pair["annual"]
    counts = Counter()
    n = sum(r["state"]["beyond"] for r in annual.values())
    jan = sum(r["january"]["beyond"] for r in annual.values()) if complete else None
    phase_bad = pair["phase_beyond"]
    first = None
    for y, row in sorted(annual.items()):
        for k in ("january", "state"):
            if k not in row:
                continue
            for field, v in row[k]["failed"].items():
                counts[field] += int(v["beyond"])
                if first is None:
                    first = [int(y), k, field]
    if complete:
        early = sum(pair["origin"][k]["beyond"] for k in ("step1", "day1"))
        strict = bool(pair["passed"] and not phase_bad)
        verify(strict == bool(total["passed"] and not (n or jan or phase_bad or early)), "preserve strict gates")
        research = eco_handoff.budget(native, candidate, pair)
    else:
        strict = early = research = None
    delta = candidate[:, : native.shape[1]] - native
    annual_end = native[364::365, 2:4]
    stock = delta[364::365, 2:4]
    sequence = np.vstack([np.zeros(2), stock])
    net = np.diff(sequence, axis=0)
    mask = (native[:, 0] == 0) != (candidate[:, 0] == 0)
    first_zero = int(np.argmax(mask) + 1) if mask.any() else None
    totals = delta[:, [0, 1]].reshape(50, 365, 2).sum(1)
    signs = int((np.sign(candidate[:, 0]) != np.sign(native[:, 0])).sum())
    first_t = total["first_failed_day"]
    t = first_t - 1 if first_t else int(total["extreme_day"]) - 1
    first_name = max((k for k in range(delta.shape[1])), key=lambda k: abs(delta[t, k]))
    return dict(
        strict=strict,
        daily=total,
        research=research,
        origin_bad=early,
        jan_bad=jan,
        dec_bad=n,
        phase_bad=phase_bad,
        signs=signs,
        first_bad_boundary=first,
        failed_fields=dict(counts),
        first_zero=first_zero,
        first_daily=dict(day=t + 1, triggered=bool(first_t), column=first_name, delta=delta[t].tolist()),
        handoff={
            y: {k: r[k]["beyond"] for k in ("january", "state") if k in r}
            for y, r in annual.items()
            if y in ("1995", "1996")
        },
        inc_peak=abs(net).max(0).tolist(),
        inc_year=(1961 + abs(net).argmax(0)).tolist(),
        end_peak=abs(stock).max(0).tolist(),
        end_year=(1961 + abs(stock).argmax(0)).tolist(),
        end_delta=stock[-1].tolist(),
        net15=(stock[-1] - stock[34]).tolist(),
        growth5_peak=abs(sequence[5:] - sequence[:-5]).max(0).tolist(),
        endpoints=annual_end.tolist(),
        end_series=stock.tolist(),
        flux=totals.tolist(),
        daily_rmse=np.sqrt((delta**2).mean(0)).tolist(),
        flux_mae=abs(delta[:, :2]).mean(0).tolist(),
        cumulative=delta[:, :2].sum(0).tolist(),
        over_by_field=np.count_nonzero(abs(delta) > 1e-8, axis=0).tolist(),
        max_day=(1 + abs(delta).argmax(0)).tolist(),
    )


def read(root, batch, origins, row, r, daily, candidate, z):
    meta, native = baseline.native(batch, row)
    drivers = driver_match(row, meta, r)

    def load(key):
        return baseline.array(z.read("plain/" + key + ".npz"))

    if meta["schema"] == "28d":
        pair = full_pair(root, row, origins, meta, native, r, daily, candidate, load)
    else:
        pair = partial(root, row, meta, native, r, daily, candidate, load)
    return dict(**summarize(native, candidate, pair), drivers=drivers), pair
