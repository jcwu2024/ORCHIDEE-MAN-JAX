"""Independent original-parameter PFT14 research API.

The condition checks use the materialized column and weather, not a site list.
Use the paper cold-input reader or an equivalent checked payload. Never
feed a native trajectory or a partial legacy checkpoint into this function.
"""

from pathlib import Path

import jax
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import decoder_weather, multisoil_physical, multisoil_physics
from research.monthly_coarse_graining.delivery_capture import sha, verify
from research.monthly_coarse_graining.native_carbon_inputs import validate_deck

from .. import activity, snow, transition
from ..renewal import annual, records
from ..source_water import contract
from .water import Monitor

MONTHS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def day_number(istp):
    """The midnight endpoint belongs to the next source date (IOIPSL absolute cursor)."""
    dates = np.concatenate([30 * m + np.arange(1, n + 1) for m, n in enumerate(MONTHS)])
    return dates[(np.asarray(istp) // 48) % 365]


def weather(days):
    verify(isinstance(days, activity.Days), "missing cryosphere forcing and calendar")
    n = len(days.end_clock)
    verify(365 <= n <= 18250 and n % 365 == 0, "original full-year calendar only")
    np.testing.assert_array_equal(days.end_clock, 48 * np.arange(1, n + 1))
    np.testing.assert_array_equal(days.new_year, np.arange(n) % 365 == 0)
    x = dict(days.air._asdict(), precip_snow=days.precip_snow)
    for k, a in x.items():
        verify(a.shape == (n, 48) and a.dtype == np.float64 and np.isfinite(a).all(), "invalid " + k)
        if k not in ("u", "v"):
            verify(a.min() >= 0 if k in ("qair", "swdown", "lwdown", "precip_snow", "precip_rain") else a.min() > 0, k)
    verify(days.met.shape == (n, 48, 13) and days.met.dtype == np.float64, "meteorological features")
    for i in range(0, n, 365):
        sl = slice(i, i + 365)
        k = np.arange(i * 48 + 1, (i + 365) * 48 + 1).reshape(365, 48)
        np.testing.assert_array_equal(days.dayno[sl], day_number(k))
        subset = {key: a[sl] for key, a in x.items()}
        np.testing.assert_array_equal(
            days.met[sl],
            decoder_weather.weather(dict(subset, t2m=subset["temp_air"], rain=subset["precip_rain"], istp=k)),
        )
    return n // 365


def binding(start, deck, meta):
    """Recheck the prepared payload. The cold reader also verifies the 14 PFTs and six tiles."""
    verify(set(start) == {"site", "column", "params", "seed"}, "unknown entry")
    site = start["site"]
    col = start["column"]
    verify(sha(deck) == meta["deck"] and meta["date0"] == 715765, "wrong deck or origin")
    verify(transition.check_deck(deck) == meta["flags"], "phase switches")
    verify(multisoil_physics.audit_deck(deck) == meta["controls"], "hydrology")
    contract.switches(deck)
    values = dict(line.split(" = ", 1) for line in deck.decode().splitlines())
    params = validate_deck(values, dict(parameter_readback=meta["parameters"]))
    verify(params.shape == (4,) and start["params"].dtype == np.float64, "parameters")
    np.testing.assert_array_equal(params, start["params"])
    names = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")
    verify(
        meta["arjv"] == float(site.arjv) == float(values["ARJV__00014"])
        and meta["effective"] == meta["executed"] == dict(zip(names, params, strict=True), ARJV=meta["arjv"]),
        "not original effective parameters",
    )
    optics = snow.optics(values)
    for key, val in pkg.flatten(optics).items():
        np.testing.assert_array_equal(pkg.flatten(site.snow["optics"])[key], val)
    verify(set(site.snow) == {"snowdz", "snowtemp", "snowrho", "optics"}, "snow static layout")
    multisoil_physical.check_texture(site, meta["njsc"])
    np.testing.assert_array_equal(site.heat.veget_max, [[0.0, 1.0]])
    verify(
        int(col.clock) == 0 and not np.any(col.plant.carbon) and col.plant.veget == 1 and col.plant.lai == 0,
        "cold start required",
    )
    verify(
        np.min(col.fast.thermal.ptn) > 274.15
        and np.all(np.asarray(site.water.dh) > 0)
        and not np.any(site.snow["snowdz"])
        and not np.any(col.fast.soil.soil.us)
        and np.isclose(np.sum(start["seed"][:12]), meta["seed_gC"], rtol=0, atol=1e-12),
        "cold domain",
    )
    from ..global_validation.drivers import arrays_sha

    bare = site._replace(snow={k: v for k, v in site.snow.items() if k != "optics"})
    verify(
        arrays_sha(pkg.flatten(dict(start, site=bare))) == meta["initial"]
        and arrays_sha({"tide": site.tide}) == meta["tide"],
        "unmatched physical cold packet",
    )
    return records.tree_signature(pkg.flatten(start))


def simulate(directory, start, days, deck, inputs, *, mode="strict", label="column", deadline=None, report=None):
    """Run 1–50 whole noleap years from the same cold state, or report the first refusal.

    directory must be new/empty. The public call accepts numeric payloads,
    not a station identifier. 'source' preserves the strict votes and only
    recognizes the audited finite mechanisms. Both paths run the same physics.
    """
    home = Path(directory).resolve(strict=True)
    verify(home.is_dir() and not any(home.iterdir()), "nonempty output")
    verify(
        mode in ("strict", "source") and jax.config.jax_enable_x64 and not jax.config.jax_disable_jit,
        "mode or precision",
    )
    log = {} if report is None else report
    verify("files" not in log and not log.get("release"), "existing result")
    log.update(
        key=label,
        input=inputs,
        files={},
        mode=mode,
        release=False,
        teacher=False,
        gradient=False,
        assimilation=False,
        status="error",
    )
    log["initial"] = binding(start, deck, inputs)
    years = weather(days)
    np.testing.assert_array_equal(days.air.qair[0, 0], start["column"].fast.qsurf)
    np.testing.assert_array_equal(days.air.temp_air[0, 0], start["column"].plant.t2m_month)
    verify(inputs["days_digest"] == records.tree_signature(pkg.flatten(days)), "wrong driver bytes")
    for i, item in enumerate(inputs["weather"]):
        verify(np.all(days.air.ccanopy[365 * i : 365 * (i + 1)] == item["co2"]), "wrong annual CO2")
    verify([r["year"] for r in inputs["weather"]] == list(range(1961, 1961 + years)), "unbound source years")
    audit = Monitor(home, deck, start, days, source=mode == "source")
    annual.run(home, start, days, log, deadline=deadline, water_trial=audit)
    log["strict_water"] = bool(log["audit"]["strict"]) if log["status"] in ("complete", "probe") else None
    if "exit" in log and log["exit"].get("reason") in ("bad_soil", "bad_snow", "bad_combined", "unrecognized_water"):
        log["strict_water"] = False
    if report is None:
        log.update(scope="standalone", code="local")
        records.seal(home, log)
    return log
