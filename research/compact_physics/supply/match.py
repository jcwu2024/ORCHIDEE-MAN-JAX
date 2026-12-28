"""Keep finite-prefix agreement, full-period gates, diagnostic label access and release distinct."""

from dataclasses import asdict

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import large_check
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_net as net
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import domain, eco_handoff, phase_pair, phase_reader
from .. import phase_long as base
from ..evidence import audit
from ..readiness import raw
from . import observe, replay, water
from . import portable as port


def main_probe(data):
    x, y = (pkg.read_npz(data / "main" / name, port.MAIN[name]) for name in ("day1-raw.npz", "block-raw.npz"))
    a = {k: np.concatenate((x[k], y[k])) for k in x}
    daily = pkg.read_npz(data / "main/daily.npz", port.MAIN["daily.npz"])
    np.testing.assert_array_equal(a["clock"], np.arange(17521, 18913))
    np.testing.assert_array_equal(a["hydrol_transpir"], a["transpir"])
    area = a["area0"] * a["vegtot"]
    water.partition(a["transpir"], a["rootsink"], a["us_in"], a["hum_in"], area)
    water.factors(a["transpir"], a["transpot"], a["vbeta3"], a["vbeta3pot"], a["clock"])
    q = {"obs": np.column_stack([daily[k] for k in replay.obs_columns])}
    for k in (*origin.DAWN, "inundation"):
        q[k] = a[k][::48]
    for k in ("humrel", "qsurf", "growth", "shumdiag", "stempdiag"):
        q[k] = a[k].reshape(29, 48, *a[k].shape[1:])
    for k in ("humrel", "qsurf"):
        q["next_" + k] = a["exit_" + k][47::48]
    for k in ("roots", "moisture"):
        q[k] = a[k][47::48]
    verify(set(q) == set(cache.TARGETS), "main supervision")
    side = dict(
        rootsink=a["rootsink"].reshape(29, 48, 11),
        area=area.reshape(29, 48),
        transpot=a["transpot"].reshape(29, 48),
        transpir=a["transpir"].reshape(29, 48),
    )
    return q, side


def probe_delta(data, z, flux):
    """141, fixed 1962 days 1..29, no rescaling or fitted lag."""
    q, s = main_probe(data)
    np.testing.assert_array_equal(z["clock"][365:394], 48 * np.arange(366, 395))
    compare = audit.fields_match(q, {k: z[k][365:394] for k in q})
    actual = dict(transpir=z["transpir"][365:394], **{k: flux[k][:29] for k in observe.SIDE})
    delta = audit.fields_match(s, actual)
    return dict(
        first=17521,
        last=18912,
        targets=compare,
        supply=delta,
        actual=float(actual["transpir"].sum()),
        potential=float(actual["transpot"].sum()),
        negative=int((actual["transpot"] < 0).sum()),
        passed=not (compare["beyond"] or delta["beyond"]),
    )


def prefix_codec(code, path, example):
    """Use both real D10 items and require the checked two-year cache to round-trip exactly."""
    short = large_check.prefix(example, 2)
    pin = code["pack"](path, short)
    new = code["unpack"](path, pin)
    check = cache.compare_batch(short, new)
    fingerprints = {}
    for mode in check:
        a, b = (code["fingerprint"](net.item(ex, mode)) for ex in (short, new))
        verify(a == b, "changed training inputs")
        fingerprints[mode] = a
    return dict(pin=pin, bytes=path.stat().st_size, check=check, fingerprints=fingerprints)


def readback(data, home, report, case, days):
    code = port.codec(data)
    row = report["runs"]["labels"]
    side = report["runs"]["supply"]
    entering = {k: float(getattr(case.start["column"].fast, k)) for k in ("humrel", "qsurf")}
    n = case.years
    r = dict(blocks={}, negative=[], registered=False, extra_in_training=False)
    offset = 0
    parts = []
    for year in store.ENDS if n == 50 else (1962,):
        z = base.read(home / "labels", row, "labels-" + str(year))
        size = (year - 1960) * 365 - offset
        verify(len(z) == 54 and len(z["obs"]) == size, "missing labels")
        np.testing.assert_array_equal(z["clock"], days.end_clock[offset : offset + size])
        exit_values = raw.validate(code, z, size, entering)
        for i in np.flatnonzero(z["obs"][:, 0] < 0):
            r["negative"].append(
                dict(
                    year=1961 + (offset + int(i)) // 365,
                    doy=1 + int(i) % 365,
                    clock=int(z["clock"][i]),
                    gpp=float(z["obs"][i, 0]),
                    npp=float(z["obs"][i, 1]),
                    leaf=float(z["carbon"][i, 0]),
                )
            )
        parts.append({k: z[k] for k in cache.TARGETS})
        for j in range(0, size, 365):
            key = str(1961 + (offset + j) // 365)
            flux = base.read(home / "supply", side, "flux-" + key)
            known = side["observed"][key]["readback"]
            verify(
                observe.side(flux, {k: z[k][j : j + 365] for k in ("transpir", "clock")}) == known, "side series reread"
            )
            if case.site == port.CONTROL and key == "1962":
                r["probe"] = probe_delta(data, z, flux)
        r["blocks"][str(year)] = dict(first=offset * 48 + 1, last=int(z["clock"][-1]), inlet=entering, exit=exit_values)
        entering = exit_values
        offset += size
    fields = cache.join(parts)
    verify(offset == 365 * n and sum(v.size for v in fields.values()) == 1235 * offset, "target count")
    ex = cache.example(case.start, days, fields, case.start["params"])
    r["cache"] = phase_reader.check_example(ex, fields)
    r["prefix"] = prefix_codec(code, home / "prefix.npz", ex)
    for k in ("humrel", "qsurf"):
        np.testing.assert_array_equal(getattr(ex.sample.target, k)[:, :47], fields[k][:, 1:])
        np.testing.assert_array_equal(getattr(ex.sample.target, k)[:, 47], fields["next_" + k])
    np.testing.assert_array_equal(ex.sample.plant[..., -1], days.new_year)
    for k in ("roots", "moisture"):
        np.testing.assert_array_equal(getattr(ex.sample, k), fields[k])
    r.update(days=offset, values=1235 * offset, strict_release=False)
    return r


def reference_prefix(case):
    """Decode only sealed original two-year references. No simulation or Compact substitution."""
    verify(case.years == 2 and case.ref is not None, "pilot reference")
    prev, stock = "-", 0.0
    for i, yr in enumerate((1961, 1962)):
        key = str(yr)
        path = case.paths["native"] / key
        pin = case.ref["years"][key]
        info, days, jan, dec = pairs.native_year(path, yr, case.weather, pin, prev, stock)
        prev, stock = pin, days[-1, 6]
        phase = {}
        for name, k, digest in (("day1", 48, info["first_sha"]), ("final", 17520, info["final"])):
            phase[name] = phase_pair.profiles(pairs.checkpoint(path, name, digest, 17520 * i + k, k - 1, info["njsc"]))
        if i == 0:
            first = pairs.checkpoint(path, "step1", info["cold"]["first_half_hour_sha"], 1, 0, info["njsc"])
            phase["step1"] = phase_pair.profiles(first)
        yield key, info, days, jan, dec, phase


def small(home, report, case):
    """The existing ten fields, zero-day mask, projected states, and liquid and ice profiles. Never a release."""
    plain = report["runs"]["plain"]

    def load(key):
        return base.read(home / "plain", plain, key)

    trial = cold.ledger(load("daily"), plain["amount"])
    z = base.read(home / "labels", report["runs"]["labels"], "labels-1962")
    rows, tests, annual = [], {}, {}
    for i, (key, info, days, jan, dec, phase) in enumerate(reference_prefix(case)):
        rows.append(days)
        if i == 0:
            step = load("step1")
            fast = {k.removeprefix("fast."): v for k, v in step.items() if k.startswith("fast.")}
            origin_check = pairs.origin(
                case.paths["native"] / key,
                info,
                case.weather,
                dict(step1=fast, day1=phase_pair.column_only(load("day1"))),
                jan,
            )
            tests.update({k: origin_check[k] for k in ("step1", "day1")})
            tests["step1_phase"] = pairs.state_score(phase["step1"], phase_pair.phase_only(step))
        final = load(key)
        dawn = load("jan-" + key)
        part = trial[i * 365 : (i + 1) * 365]
        np.testing.assert_allclose(audit.stocks(final), part[-1, 2:4], rtol=0, atol=1e-8)
        projected, ae = pairs.projection(
            dec, audit.carried(phase_pair.column_only(final)), 1 - float(z["veget"][365 * (i + 1) - 1])
        )
        first = pairs.january(jan)
        tests[key + "_january"] = pairs.state_score(first, {k: z[k][365 * i] for k in first})
        tests[key + "_end"] = pairs.state_score(dec, projected)
        tests[key + "_jan_phase"] = pairs.state_score(phase["day1"], phase_pair.phase_only(dawn))
        tests[key + "_end_phase"] = pairs.state_score(phase["final"], phase_pair.phase_only(final))
        annual[key] = dict(ae=ae, daily=audit.ten(days, part), end=(part[-1, 2:4] - days[-1, 2:4]).tolist())
    ref = np.concatenate(rows)
    daily = audit.ten(ref, trial)
    return dict(
        full=False,
        through=1962,
        daily=daily,
        annual=annual,
        states=tests,
        release=False,
        prefix_passed=daily["passed"] and not any(x["beyond"] for x in tests.values()),
    )


def pair(home, report, case):
    if case.ref is None:
        return dict(
            full=False,
            through=1960 + case.years,
            release=False,
            reason="missing_independent_reference",
            events=[asdict(e) for e in domain.pair_events(None)],
        )
    if case.years == 2:
        return small(home, report, case)
    verify(case.years == 50 and case.site in port.protocol.EIGHT, "undeclared native series")
    r = dict(
        input_identity=case.identity,
        through=2010,
        full=True,
        trace_and_regression=not report["control"]["bits_different"],
    )
    trial, series = phase_pair.compare(home, report, case, case.start, r)
    verify(
        len(r["phase_states"]) == 101 and r["legacy"]["reference"] == case.read("pairs")["daily"], "baseline mismatch"
    )

    def candidate():
        if r["phase_beyond"]:
            raise domain.OutOfDomain(domain.Event("pair", "phase_state"))
        return trial, r

    selected, events = domain.route(
        case.identity, candidate, lambda: domain.Series("full_jax", case.identity, 1, 876000, series)
    )
    diff = (trial.days - series)[364::365, 2:4]
    r.update(
        selected=selected.engine,
        events=[asdict(e) for e in events],
        release=False,
        d7=eco_handoff.budget(series, trial.days, r),
        net15=(diff[-1] - diff[34]).tolist(),
    )
    return r


def archived(data, case):
    import json

    index = json.loads((data / "windows/index.json").read_bytes())
    verify(
        case.site == port.CONTROL and index["source"] == port.WINDOWS and case.identity == index["identity"],
        "Windows control",
    )
    return dict(runs={k: dict(files=v, amount=case.weather["seed_gC"]) for k, v in index["files"].items()})


def platform_delta(data, home, report, case):
    windows = archived(data, case)
    base_dir = data / "windows"

    def both(mode, k):
        return tuple(base.read(p / mode, r["runs"][mode], k) for p, r in ((base_dir, windows), (home, report)))

    ledger = [cold.ledger(z, case.weather["seed_gC"]) for z in both("plain", "daily")]
    daily = audit.ten(*ledger)
    states = {k: pairs.state_score(*both("plain", k)) for k in port.EDGES}
    first, second = both("labels", "labels-1962")
    targets = audit.fields_match(*({k: z[k] for k in cache.TARGETS} for z in (first, second)))
    return dict(
        daily=daily,
        states=states,
        targets=targets,
        all_labels=audit.fields_match(first, second),
        passed=daily["passed"] and not any(s["beyond"] for s in states.values()) and not targets["beyond"],
    )
