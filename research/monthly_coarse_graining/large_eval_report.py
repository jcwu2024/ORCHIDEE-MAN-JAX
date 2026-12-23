"""Read committed D3 forecasts and recompute the carbon and intervention scores from saved daily records."""

import json

import numpy as np

from . import compact_run
from . import large_cost_report as costs
from . import large_eval as ev
from . import large_eval_core as core
from . import large_eval_score as score
from . import large_eval_speed as timed
from . import large_reference as ref
from . import large_run as run
from . import large_training_report as training
from . import teacher50_store as store
from .delivery_capture import verify


def validate_call(call, key, mode, params):
    sign = mode == "signed"
    n = ref.DAYS if key == "full" else ref.PROBE_DAYS
    verify(
        call["signed"] is sign and call["days"] == n and call["initial_clock"] == 0,
        "wrong forecast entrance, clock or length",
    )
    arm = "base" if key == "full" else key
    np.testing.assert_array_equal(call["parameters"], np.array(params) * ref.daily_labels.ARMS[arm])
    if call["status"] == "failed":
        ev.admissible(call, None, None, sign, n)
        return False
    verify(
        call["status"] == "ok"
        and call["last_clock"] == 48 * n
        and call["first_day_clock"] == 48
        and call["carbon_valid_prefix_days"] == n
        and max(call["closure"].values()) < 1.0e-8
        and (sign or call["negative_days"] == 0),
        "invalid accepted trajectory",
    )
    return True


def observations(obs, call=None, n=ref.DAYS):
    verify(
        obs.shape == (n, len(compact_run.OBS)) and obs.dtype == np.float64 and np.isfinite(obs).all(),
        "daily observations",
    )
    residual = obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1]
    verify(np.max(abs(residual)) < 1.0e-8, "daily net carbon ledger")
    if call is not None:
        np.testing.assert_array_equal(obs[-1, 2:4], [call["terminal"][s] for s in score.STOCK])
        verify(int((obs[:, 0] < 0).sum()) == call["negative_days"], "negative record count")
        costs._same(np.max(abs(residual)), call["closure"]["npp_gC"], "NPP audit")


def read_mode(folder, row, physical, mode):
    item = row["modes"][mode]
    verify(item == json.loads((folder / (mode + ".json")).read_bytes()), "forecast readback")
    calls = item["calls"]
    probe = row["site"] in ref.SITES
    expected = ("full", *ref.ARMS) if probe else ("full",)
    verify(tuple(calls) == expected, "missing scenario")
    ok = {key for key in expected if validate_call(calls[key], key, mode, row["params"])}
    names = {"probe_" + key for key in ok if key != "full"}
    if "full" in ok:
        names.update(("obs", "annual", "process"))
    verify(bool(names) == bool(item["checksum"]), "missing output or accepted rejected outputs")
    fields = ref.pkg.read_npz(folder / (mode + ".npz"), item["checksum"]) if names else {}
    verify(set(fields) == names, "unexpected accepted trajectories")
    outcome = prefix = response = None
    if "full" in ok:
        observations(fields["obs"], calls["full"])
        np.testing.assert_array_equal(core.annual(fields["obs"]), fields["annual"])
        outcome = score.yearly(fields["annual"], physical["annual"], fields["process"])
        if probe:
            prefix = ev.common_prefix(fields["probe_base"], fields["obs"])
    if probe:
        for k in ref.ARMS:
            if k in ok:
                observations(fields["probe_" + k], calls[k], ref.PROBE_DAYS)
        if set(ref.ARMS) <= ok:
            a, b = [{k: s["probe_" + k] for k in ref.ARMS} for s in (physical, fields)]
            response = ev.prior.response(a, b)
    verify(prefix == item["prefix"] and outcome == item["outcome"], "unreproducible annual scores")
    verify(response == item["response"], "unreproducible intervention result")
    return fields


def read_site(folder, site, spec, pin):
    row, _ = store.sealed(folder, pin)
    verify(row["site"] == site and row["spec"] == spec and tuple(row["modes"]) == score.MODES, "site identity")
    physical = ref.pkg.read_npz(folder / "physical.npz", row["physical"])
    expected = {"obs", "annual"}
    observations(physical["obs"])
    np.testing.assert_array_equal(core.annual(physical["obs"]), physical["annual"])
    if site in ref.SITES:
        expected.update("probe_" + k for k in ref.ARMS)
        manifest = json.loads(ref.origin.verified(ev.bulk.HERE / "BRIDGE_ORIGIN_MANIFEST.json", ref.pilot.D1))
        r = row["response_identity"]
        verify(
            r["receipt"] == manifest["teachers"][site]["response"]
            and r["inputs"] == ref.origin.locked(site)["inputs"]
            and r["nominal"] == ref.origin.locked(site)["physical50"]
            and r["weather_days"] == ref.PROBE_DAYS
            and r["comparison"]["days"] == ref.PROBE_DAYS
            and r["comparison"]["fields"] == 33
            and r["comparison"]["max_abs"] <= 1.0e-8
            and r["comparison"]["zero_mismatches"] == 0,
            "response pin or no-change control",
        )
        ev.common_prefix(physical["probe_base"], physical["obs"])
        for arm in ref.ARMS:
            observations(physical["probe_" + arm], n=ref.PROBE_DAYS)
    else:
        verify(row["response_identity"] is None, "unexpected intervention")
    verify(set(physical) == expected, "physical targets")
    fields = {mode: read_mode(folder, row, physical, mode) for mode in score.MODES}
    gap = None
    if all("obs" in a for a in fields.values()):
        gap = float(np.max(np.abs(fields["strict"]["obs"] - fields["signed"]["obs"])))
    return dict(
        params=row["params"],
        arjv=row["ARJV"],
        physical=row["physical"],
        target=physical["annual"],
        modes=row["modes"],
        series={k: (f.get("annual"), f.get("process")) for k, f in fields.items()},
        entrance_max_abs=gap,
    )


def speed(root, cohort, model, fit_stamp, pin, sites):
    _, r, digest = run.read(root, cohort, model, "speed", timed.SOURCES, pin=pin)
    site = ev.fit.cost.SITE
    verify(
        r["fit"] == fit_stamp
        and r["evaluation"] == ev.contract()
        and r["release"] == fit_stamp["release"]
        and r["site"] == site
        and r["inputs"] == ev.bulk.pilot()["sites"][site]["inputs"],
        "speed identity",
    )
    parameters = sites[site]["params"]
    checked = costs._speed(r, dict(nominal_parameters=parameters), r["speed"]["status"] == "ok")
    gaps = {}
    for mode in score.MODES:
        forward = r["speed"][mode]["forward"]
        trajectory = sites[site]["modes"][mode]["calls"]["full"]
        if trajectory["status"] == forward["status"] == "ok":
            stock = forward["warmup"]["diagnostics"]["terminal"]
            gaps[mode] = max(abs(trajectory["terminal"][k] - stock[k]) for k in score.STOCK)
        else:
            gaps[mode] = None
    ranges = {
        kind + "_" + key: r["speed"]["signed"][kind].get(key)
        for kind in ("forward", "reverse")
        for key in ("min_s", "max_s")
    }
    return dict(**training.receipt(r, digest), metrics=checked, terminal_gap=gaps, hot_ranges=ranges)


def collect(root, cohort, model, training_record, release_digest, eval_pin, speed_pin):
    folder, r, pin = run.read(root, cohort, model, "eval", ev.SOURCES, pin=eval_pin)
    fit_stamp = training_record["joint"]["final"]
    ds = ev.data.Dataset(root, "P3", release_digest)
    trained = ev.data.Dataset(root, cohort, training_record["release"])
    verify(
        r["fit"] == fit_stamp
        and r["evaluation"] == ev.contract()
        and r["release"] == release_digest
        and tuple(r["trained"]) == trained.sites
        and r["roster"] == ds.roster
        and tuple(r["sites"]) == ds.sites
        and tuple(r["response_sites"]) == ref.SITES,
        "evaluation identity",
    )
    sites = {s: read_site(folder / s, s, ds.roster[s], digest) for s, digest in r["sites"].items()}
    timing = speed(root, cohort, model, fit_stamp, speed_pin, sites)
    return dict(**training.receipt(r, pin), release=release_digest, fit=fit_stamp["report"], speed=timing), sites
