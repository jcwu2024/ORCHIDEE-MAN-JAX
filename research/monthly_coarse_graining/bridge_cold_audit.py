"""Post-run evidence checks. This is the only cold-study module that opens C108 states.

The only pickle inputs accepted here are local, hash-matched native packets
and the pinned, pre-existing C108 control bundles. Never use untrusted data.
"""

import io
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import bridge_cold_input as inputs
from . import bridge_cold_native as native
from . import bridge_cold_run as run
from . import compact_package as package
from . import hybrid_run
from .delivery_capture import SLOW, sha, verify
from .fit_water import scripts

COLD = native.BASE / "bridge_644ca7bf/cold1961"
OLD_REPORT = "c3472c07e614cce2bb449d861704e26f1c47fe9d24e020397700d3f45748bbee"
OLD = native.BASE / "bridge_644ca7bf/expand/assess/long/43"
LONG = native.BASE / "shared_20261219/long_panel"


def checked(path, digest):
    data = path.read_bytes()
    verify(sha(data) == digest, ("file identity", str(path)))
    return data


def sealed(folder):
    verify(not (folder / "failure.json").exists(), "failed attempt")
    seal = json.loads((folder / "complete.json").read_bytes())
    r = json.loads(checked(folder / "run.json", seal["report"]))
    verify(r["physics"] == native.PHYSICS and r["precision"] == "float64" and r["backend"] == "cpu", "delivery")
    return r, seal["report"]


def ten(a, b):
    """a = reference, b = candidate. Compare all ten daily fields and zero-GPP days."""
    verify(a.shape == b.shape and a.ndim == 2 and len(a) > 0 and a.shape[1] == 10, "ten-field shape")
    verify(np.isfinite(a).all() and np.isfinite(b).all(), "daily values")
    x = abs(b - a)
    over = np.any(x > 1e-8, axis=1)
    mask = (a[:, 0] == 0) != (b[:, 0] == 0)
    bad = np.flatnonzero(over | mask)
    return dict(
        days=len(x),
        max_abs=float(x.max()),
        by_field=dict(zip(hybrid_run.FIELDS, x.max(0).tolist(), strict=True)),
        extreme_day=int(np.argmax(x.max(1))) + 1,
        over_days=int(over.sum()),
        zero_mismatch=int(mask.sum()),
        first_failed_day=int(bad[0]) + 1 if len(bad) else None,
        passed=not len(bad),
    )


def fields_match(reference, candidate, *, exact=False):
    """Use the existing COMPACT_TRACE mixed-unit diagnostic, separate from the absolute daily gate."""
    verify(reference.keys() == candidate.keys() and len(reference) > 0, "state field schema")
    metrics = {}
    for k, x in reference.items():
        a, b = np.asarray(x), np.asarray(candidate[k])
        verify(
            a.shape == b.shape
            and a.dtype.kind == b.dtype.kind
            and a.size > 0
            and np.isfinite(a).all()
            and np.isfinite(b).all(),
            ("state shape", k, a.shape, b.shape),
        )
        d = abs(a.astype(float) - b.astype(float))
        if exact or a.dtype.kind != "f":
            np.testing.assert_array_equal(a, b, err_msg=k)
        scale = 1e-8 + 1e-10 * abs(a.astype(float))
        metrics[k] = dict(
            size=a.size,
            max_abs=float(d.max()),
            max_scaled=float((d / scale).max()),
            beyond=int((d > scale).sum()),
            different=int(np.sum(a != b)),
        )
    return dict(
        fields=len(metrics),
        samples=sum(v["size"] for v in metrics.values()),
        different=sum(v["different"] for v in metrics.values()),
        beyond=sum(v["beyond"] for v in metrics.values()),
        max_scaled=max(v["max_scaled"] for v in metrics.values()),
        metrics=metrics,
    )


def packet_fields(state, *, step=False):
    """Read the live carried fields without an annual reset or clock realignment."""
    from . import compact_heat, compact_surface

    f = state.fields_by_component
    h, d, s = f["hydrol_previous_step_state"], f["diffuco_previous_step_state"], f[SLOW]
    fast = dict(
        soil=dict(
            soil=dict(mc=h["mc"][0, :, 3], roots=h["nroot"][0, 13], us=h["us"][0, 13, 3]),
            store=h["qsintveg"][0, 13],
            limit=h["evap_bare_lim"][0],
            ae=h["ae_ns"][0, 3],
        ),
        thermal=compact_heat.compact_heat_state_from_packet(state),
        surface=compact_surface.compact_surface_state_from_packet(state),
        ground_temperature=d["temp_sol"][0],
        qsurf=d["qsurf"][0],
        rstruct=d["rstruct"][0, 13],
        humrel=d["humrel"][0, 13],
    )
    if step:
        return package.flatten(fast)
    verify(
        s["pft_present"][0, 13]
        and not s["senescence"][0, 13]
        and not s["begin_leaves"][0, 13]
        and s["when_growthinit"][0, 13] >= 30
        and s["altmax"][0, 13] > 2,
        "established, fully thawed PFT14",
    )
    stocks = np.concatenate((s["biomass"][0, 13, :, 0], [s["age"][0, 13]], s["leaf_age"][0, 13], s["leaf_frac"][0, 13]))
    plant = dict(
        carbon=stocks,
        moiavail_week=s["moiavail_week"][0, 13],
        tsoil_month=s["tsoil_month"][0],
        soilhum_month=s["soilhum_month"][0],
        t2m_month=s["t2m_month"][0],
        lai=s["lai"][0, 13],
        vcmax=s["assim_param"][0, 13, 0],
        temp_growth=s["temp_growth"][0],
        height=s["height"][0, 13],
        veget=s["veget"][0, 13],
    )
    return package.flatten(
        dict(
            column=dict(
                fast=fast,
                plant=plant,
                inundation=d["control_inudate"][0],
                clock=np.int64(state.source_clock_runtime.last_applied_istp),
            )
        )
    )


def carried(end):
    # firstcall_season belongs to the executable boundary, not to a stored native stock.
    verify(not end["column.plant.firstcall_season"], "ordinary end of day")
    return {k: x for k, x in end.items() if k != "column.plant.firstcall_season"}


def stocks(fields):
    """Independent organ sums from the carbon vector, in tonnes dry matter/ha."""
    c = fields["column.plant.carbon"]
    return 0.02 * np.array([c[[0, 1, 3, 8, 9, 10, 11]].sum(), c[[2, 4, 5]].sum()])


def control(folder, weather):
    n, seal = sealed(folder)
    verify(n["inputs"] == weather["inputs"] and n["runtime"] == weather["runtime"], "matched native inputs")
    own = scripts(n["source"])
    if (folder / "source_at_start.py").exists():
        original = checked(folder / "source_at_start.py", n["source"]["bridge_cold_native"])
        current = Path(native.__file__).read_bytes()
        verify(original.split() == current.split(), "native source change")
        own["bridge_cold_native"] = sha(original)
    verify(own == n["source"], "native sources")
    result, series, packets = {}, [], {}
    for i, year in enumerate(("1961", "1962")):
        p = folder / year
        y = json.loads(checked(p / "year.json", n["years"][year]))
        verify(
            y["year"] == int(year)
            and y["initial_clock"] == i * 17520
            and y["last_clock"] == (i + 1) * 17520
            and y["before"] == y["after"] == weather["effective"]
            and y["deck_sha256"] == weather["inputs"]["deck"]
            and y["fields"] == list(hybrid_run.FIELDS),
            "native year",
        )
        checked(p / "used_run.def", y["deck_sha256"])
        w = weather["years"][i]
        verify(all(w[k] == y[k] for k in ("forcing_sha256", "first_forcing", "co2", "year")), "matched atmosphere")
        days = np.load(io.BytesIO(checked(p / "days.npy", y["daily"])), allow_pickle=False)
        verify(days.shape == (365, 10), "native days")
        np.testing.assert_array_equal(days[0], [y["first"][k] for k in hybrid_run.FIELDS])
        if i == 0:
            detail = y["cold"]
            verify(
                detail["initial_carbon"] == 0
                and detail["pre_main_lai"] == 0
                and detail["pre_main_veget"] == 1
                and detail["first_istp"] == 1
                and detail["mode"] == "cold_start_no_restart"
                and y["initial"] == 0,
                "native initialization",
            )
            one = pickle.loads(checked(p / "step1.pkl", detail["first_half_hour_sha"]))
            verify(
                one.tstep == 0
                and int(one.source_clock_runtime.last_applied_istp) == 1
                and one.source_clock_runtime.binding.calendar == "noleap"
                and one.source_clock_runtime.binding.date0 == weather["date0"]
                and one.source_clock_runtime.binding.dt == 1800,
                "initial source clock",
            )
            np.testing.assert_array_equal(one.fields_by_component[SLOW]["biomass"], 0)
            packets["step1"] = packet_fields(one, step=True)
            result["origin"] = detail
        else:
            np.testing.assert_allclose(y["initial"], series[-1][-1, 6], rtol=0, atol=1e-10)
        start = pickle.loads(checked(p / "day1.pkl", y["first_sha"]))
        end = pickle.loads(checked(p / "final.pkl", y["final"]))
        verify(
            int(start.source_clock_runtime.last_applied_istp) == i * 17520 + 48
            and int(start.tstep) == 47
            and int(end.source_clock_runtime.last_applied_istp) == (i + 1) * 17520
            and int(end.tstep) == 17519,
            "year handoff",
        )
        if i == 0:
            packets["day1"] = packet_fields(start)
        packets[year] = packet_fields(end)
        np.testing.assert_allclose(stocks(packets[year]), days[-1, 2:4], rtol=0, atol=1e-10)
        result[year] = dict(
            daily=y["daily"],
            final=y["final"],
            clock=y["last_clock"],
            closure=hybrid_run.audit(days, y["initial"])["closure"],
            co2=y["co2"],
        )
        series.append(days)
    combined = np.concatenate(series)
    np.testing.assert_array_equal(combined[1:, 7], 0)
    np.testing.assert_allclose(combined[0, 7], weather["seed_gC"], rtol=0, atol=1e-12)
    result.update(report=seal, timing=timing(n), full=hybrid_run.audit(combined, 0.0))
    return combined, packets, result


def timing(record):
    return {
        k: record[k]
        for k in (
            "cpu",
            "cpu_s",
            "wall_s",
            "peak_mib",
            "simulate_cpu_s",
            "simulate_wall_s",
            "load_wall_s",
            "load_cpu_s",
            "build_cpu_s",
            "build_wall_s",
        )
        if k in record
    }


def forecast(folder, site, kind, years, proof, start):
    r, seal = sealed(folder)
    verify(
        r["kind"] == kind
        and r["years"] == years
        and r["site"] == site
        and r["source"] == run.sources()
        and r["model"] == (run.MODEL if kind == "hybrid" else None)
        and r["inputs"] == proof,
        "forecast contract",
    )
    np.testing.assert_array_equal(r["params"], start["params"])
    verify(r["arjv"] == start["site"].arjv, "ARJV")
    expected = [48] + [i * 17520 for i in range(1, years + 1)]
    verify(
        [u["clock"] for u in r["calls"]] == expected
        and [u["kernel"] for u in r["calls"]] == ["cold", "364"] + ["365"] * (years - 1),
        "unbroken scan",
    )
    files = {k: package.read_npz(folder / (k + ".npz"), h) for k, h in r["files"].items()}
    f = files.pop("daily")
    expected_keys = {"day1", "1961", "1962", "step1" if kind == "physical" else "day1_decode"}
    if years == 50:
        expected_keys.add("2010")
    verify(set(files) == expected_keys, "retained state list")

    def mini(end):
        return SimpleNamespace(clock=end["column.clock"], plant=SimpleNamespace(carbon=end["column.plant.carbon"]))

    result = run.audit(kind, f, mini(files["day1"]), mini(files[str(1960 + years)]), float(start["seed"][:12].sum()))
    verify(result == r["audit"] and result["days"] == years * 365, "closure readback")
    for k, day in (("day1", 1), ("1961", 365), ("1962", 730), (str(1960 + years), years * 365)):
        verify(files[k]["column.clock"] == day * 48, "snapshot clock")
        np.testing.assert_allclose(stocks(files[k]), f["obs"][day - 1, 2:4], rtol=0, atol=1e-10)
    return f, files, dict(report=seal, audit=result, timing=timing(r))


def suffix_ledger(data):
    """Post-establishment ledger. C108's 1963 start does not plant a second cohort."""
    return np.column_stack(
        (
            data["obs"],
            data["carbon.live_carbon"],
            np.zeros(len(data["clock"])),
            data["carbon.death"],
            data["carbon.turnover"],
        )
    )


def previous(root, site, start, weather):
    """Reconstruct the two frozen B15 curves and compare initial states separately."""
    out = root / OLD
    r = json.loads(checked(out / "run.json", OLD_REPORT))
    verify(
        json.loads((out / "complete.json").read_bytes()) == dict(run=OLD_REPORT, group="train", mode="extended")
        and r["status"] == "complete"
        and r["fit"] == run.MODEL
        and r["training_windows"][site] == 24
        and r["physics"] == native.PHYSICS
        and r["parameters"] == 34512
        and r["obs"] == list(hybrid_run.FIELDS[:6]),
        "old fit",
    )
    q = r["sites"][site]
    verify(q["status"] == "ok" and q["physical"]["status"]["primary_status"] == "pass", "historical admission")
    np.testing.assert_array_equal(q["parameters"], start["params"])
    study = root / LONG
    stamps = q["physical"]["verification"]
    ini, ctr = stamps["initial"], stamps["control"]
    verify(all(z["pass_all"] for z in stamps.values()) and ini["weather"] == inputs.WEATHER[site], "old verification")
    folder = study / "cases" / site
    case = json.loads(checked(folder / "case.json", ini["case"]))
    physical = study / "control" / site
    phy = json.loads(checked(physical / "run.json", ctr["receipt"]))
    met = json.loads(checked(study / "weather" / site / "run.json", ini["weather"]))
    bundle = root / native.BUNDLE / site
    m = json.loads(checked(bundle / "manifest.json", ini["bundle"]))
    proof = weather["inputs"]
    verify(
        m["site_code"] == m["start"]["site"] == site
        and m["start"]["year"] == 1963
        and m["start"]["initial_clock"] == 35040
        and m["history"]["commit"] == "6a006d79"
        and m["deck"] == proof["deck"]
        and m["config"] == proof["config"]
        and m["mode"] == "control"
        and m["start"]["parameter_readback"] == proof["parameter_readback"]
        and case["checks"] == dict(deck_sha256=m["deck"], parameters=q["parameters"], arjv=proof["arjv"]),
        "C108 provenance",
    )
    verify(
        case["native_manifest"] == ini["bundle"]
        and case["bundle"] == m
        and case["initial"] == ini["initial"]
        and case["weather"] == ini["weather"]
        and m["package"] == weather["runtime"]["source_sha256"],
        "case manifest",
    )
    verify(
        phy["origin"]
        == dict(
            case=ini["case"],
            initial=ini["initial"],
            weather=ini["weather"],
            forcing=met["forcing"],
            bundle=m,
            mode="control",
        )
        and phy["contract"]["mode"] == "control"
        and phy["multipliers"] == [1.0] * 4
        and phy["initial_clock"] == 35040
        and phy["days"] == 17520
        and phy["daily"] == ctr["daily"]
        and phy["last_clock"] == 876000
        and phy["contract"]["parameters"] == dict(zip(native.NAMES[:4], q["parameters"], strict=True)),
        "original physics",
    )
    src = run.sources()
    for rec, required in (
        (phy, package.SOURCES),
        (r, ("daily_boundary", "rooted_boundary", "rooted_model", "daily_canopy", "daily_reduced")),
    ):
        verify(
            rec["runtime"] == weather["runtime"]
            and rec["physics"] == native.PHYSICS
            and set(required) <= rec["source"].keys()
            and all(src[k] == rec["source"][k] for k in src.keys() & rec["source"].keys()),
            "model runtime or source",
        )
    for sub in (bundle, folder):
        checked(sub / "used_run.def", m["deck"])
    packet = pickle.loads(checked(bundle / "start.pkl", m["start"]["checkpoint_sha256"]))
    verify(
        packet["end_year"] == 1962 and packet["landpoint_id"] == site and packet["state"].tstep == 17519, "C108 station"
    )
    initial = packet_fields(packet["state"])
    old = package.read_npz(folder / "initial.npz", ini["initial"])
    np.testing.assert_array_equal(old["params"], start["params"])
    verify(
        initial["column.clock"] == old["column.clock"] == 35040 and old["column.plant.firstcall_season"], "old clock"
    )
    # The old export has already prepared the geometric root reset for next January.
    for k, x in initial.items():
        if k != "column.fast.soil.soil.roots":
            np.testing.assert_array_equal(x, old[k], err_msg=k)
    np.testing.assert_array_equal(old["column.fast.soil.soil.roots"], old["site.initial_roots"])

    def static(raw):
        return {k: v for k, v in raw.items() if k.startswith("site.")}

    diff = fields_match(static(old), static(package.flatten(start)))
    changed = [k for k, v in diff["metrics"].items() if v["different"]]
    verify(not diff["beyond"] and set(changed) <= {"site.surface.soilalb_bg", "site.heat.refsoc"}, "static site")
    base = package.read_npz(physical / "daily.npz", ctr["daily"])
    ref = package.read_npz(out / site / "reference.npz", q["reference"])
    verify(set(ref) == {"clock", "obs", "carbon.valid"}, "reference")
    fields_match(ref, {k: base[k] for k in ref}, exact=True)
    stem = out / site / "strict"
    strict = q["backends"]["strict"]
    attempt = json.loads(checked(stem / "attempt.json", strict["attempt_receipt"]))
    verify(
        attempt["status"] == "ok"
        and all(strict[k] == v for k, v in attempt.items())
        and attempt["last_clock"] == 876000,
        "old strict receipt",
    )
    learned = package.read_npz(stem / "base.npz", strict["daily"])
    end = package.read_npz(stem / "base-end.npz", strict["final"])
    np.testing.assert_allclose(stocks(end), learned["obs"][-1, 2:4], rtol=0, atol=1e-10)
    records = {}
    for key, f, h in (("physical", base, ctr["daily"]), ("hybrid", learned, strict["daily"])):
        np.testing.assert_array_equal(f["clock"], 35040 + 48 * np.arange(1, 17521))
        verify(
            f["carbon.valid"].all() and all(len(x) == 17520 and np.isfinite(x).all() for x in f.values()), "old daily"
        )
        records[key] = dict(daily=h, **hybrid_run.audit(suffix_ledger(f), old["column.plant.carbon"][:12].sum()))
    return (
        initial,
        old,
        base,
        learned,
        dict(
            report=OLD_REPORT,
            physical_report=ctr["receipt"],
            original_case=ini["case"],
            initial=ini["initial"],
            manifest=ini["bundle"],
            checkpoint=m["start"]["checkpoint_sha256"],
            old_commit=m["history"]["commit"],
            reference=q["reference"],
            hybrid_attempt=strict["attempt_receipt"],
            static=diff,
            **records,
        ),
    )


def entry(root, site):
    """Use exactly the predeclared sites and admitted attempt IDs."""
    verify(site in native.SITES, "station scope")
    path = root / COLD / site[:3]
    case = path / ("input02" if site == native.SITES[0] else "input01")
    weather, report = sealed(case)
    both = {}
    for years in (2, 50):
        start, days, proof = inputs.load(root, case, site, full=years == 50)
        verify(proof["report"] == report and len(days.end_clock) == 365 * years, "cold input length")
        both[years] = proof
    fresh, _ = native.inputs(root, site, weather["runtime"])
    verify(
        fresh == weather["inputs"] and weather["initial_clock"] == 0 and weather["date0"] == 715765, "effective source"
    )
    np.testing.assert_array_equal(start["column"].plant.carbon, 0)
    np.testing.assert_array_equal(start["column"].fast.soil.soil.mc, np.full(11, 0.3))
    return path, weather, start, days, both


def paired(path, site, kind, proofs, start):
    short, saved, early = forecast(path / (kind + "2_01"), site, kind, 2, proofs[2], start)
    data, files, long = forecast(path / (kind + "50_01"), site, kind, 50, proofs[50], start)
    prefix = fields_match(short, {k: v[:730] for k, v in data.items()}, exact=True)
    snapshots = {k: fields_match(v, files[k], exact=True)["samples"] for k, v in saved.items()}
    return (
        data,
        files,
        dict(
            early=early,
            full=long,
            prefix_samples=prefix["samples"],
            prefix_fields=prefix["fields"],
            snapshot_samples=snapshots,
        ),
    )


def annual_closure(days, record, packet_total, ledger_total):
    """Reproduce row_for's NumPy sum exactly and separately check the continuous JAX ledger."""
    verify(record["previous_carbon"] == packet_total, "annual native initial carbon")
    np.testing.assert_allclose(packet_total, ledger_total, rtol=0, atol=1e-10)
    result = hybrid_run.audit(days, packet_total)
    verify(all(record[k] == v for k, v in result.items()), "annual native closure")
    continuous = hybrid_run.audit(days, ledger_total)
    return dict(packet_minus_ledger_gC=float(packet_total - ledger_total), continuous=continuous["closure"])


def read_tail(root, folder, summary, weather, prefix, through):
    """Verify the native chain and ten-field ledger. Never used by a forecast."""
    from . import bridge_cold_continuation as continuation
    from .delivery_capture import digest_state

    verify(1962 <= through <= 2010, "native coverage")
    site = weather["inputs"]["site"]
    n, seal = sealed(folder / "native01")
    contract = continuation.contract_for(site, seal)
    prev, raw, prior = continuation.predecessor(folder / "native01/1962", 1962, contract, n)
    verify(raw == summary["1962"]["final"], "linked 1962")
    met = json.loads(checked(root / inputs.OLD / site / "run.json", contract["weather"]))["years"]
    previous = digest_state(prev)
    carbon = prefix[-1, 6]
    packet_total = float(np.asarray(prev.fields_by_component[SLOW]["biomass"])[0, 13].sum())
    series = [prefix]
    rows = {}
    for year in range(1963, through + 1):
        p = folder / "native_tail01" / str(year)
        h = json.loads((p / "complete.json").read_bytes())["report"]
        rec = json.loads(checked(p / "receipt.json", h))
        y = json.loads(checked(p / "year.json", rec["annual"]))
        clock = (year - 1961) * 17520
        verify(
            rec["runtime"] == n["runtime"]
            and rec["physics"] == native.PHYSICS
            and rec["prior_annual"] == prior
            and y["year"] == year
            and y["initial_clock"] == clock
            and y["last_clock"] == clock + 17520
            and y["days"] == 365
            and y["contract"] == contract
            and y["previous_sha256"] == raw
            and y["start_state"] == previous
            and y["deck_sha256"] == n["inputs"]["deck"]
            and y["parameters"] == n["inputs"]["parameter_readback"]
            and y["arjv"] == n["inputs"]["arjv"]
            and [a["days"] for a in y["calls"]] == [28] * 13,
            "annual native contract",
        )
        verify(
            all(y[k] == met[year - 1963][k] for k in ("year", "days", "forcing_sha256", "first_forcing", "co2")),
            "matched forcing",
        )
        checked(p / "used_run.def", y["deck_sha256"])
        lines = checked(p / "days.jsonl", y["daily_sha256"]).splitlines()
        records = [json.loads(z) for z in lines]
        verify(
            len(records) == 365
            and all(r["day"] == j and r["clock"] == clock + 48 * j for j, r in enumerate(records, 1)),
            "native year clock",
        )
        a = np.asarray([[v[k] for k in hybrid_run.FIELDS] for v in records])
        np.testing.assert_array_equal(a[:, 7], 0.0)
        boundary = annual_closure(a, y, packet_total, carbon)
        state, raw, prior = continuation.predecessor(p, year, contract)
        previous = y["last_state"]
        carbon = a[-1, 6]
        biomass = np.asarray(state.fields_by_component[SLOW]["biomass"])[0, 13]
        packet_total = float(biomass.sum())
        stock = biomass[:, 0]
        np.testing.assert_allclose(stock.sum(), carbon, rtol=0, atol=1e-10)
        np.testing.assert_allclose(stocks({"column.plant.carbon": stock}), a[-1, 2:4], rtol=0, atol=1e-10)
        rows[str(year)] = dict(
            report=h,
            annual=prior,
            final=raw,
            ledger=y["daily_sha256"],
            boundary=boundary,
            timing=timing(rec),
            weather={k: y[k] for k in ("year", "days", "forcing_sha256", "first_forcing", "co2")},
        )
        series.append(a)
    full = np.concatenate(series)
    return full, dict(through=through, chain=rows, full=hybrid_run.audit(full, 0.0))
