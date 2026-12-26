"""Whole-site routing for the 1961–2010 paper run.

Adapters must authenticate the inputs, budgets and complete pair evidence.
Only explicit domain failures can interrupt Compact and start another engine.
A missing pair never confers permission to use the candidate.
"""

from dataclasses import dataclass, field

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify


@dataclass(frozen=True)
class Event:
    stage: str
    reason: str
    clock: int | None = None  # one-based source interval, never a wall-clock time
    details: dict = field(default_factory=dict)


class OutOfDomain(Exception):
    def __init__(self, event: Event):
        self.event = event
        super().__init__(event.reason)


@dataclass(frozen=True)
class Series:
    engine: str
    identity: str  # digest of the request, including the input, deck, parameter arm and mode
    first_clock: int
    last_clock: int
    days: np.ndarray

    def check(self, engine, identity):
        from research.monthly_coarse_graining import hybrid_run

        verify(self.identity == identity and self.engine == engine, "wrong site, arm, input or engine")
        verify((self.first_clock, self.last_clock) == (1, 876000), "requires the whole cold-start simulation")
        verify(
            self.days.shape == (18250, 10) and self.days.dtype == np.float64 and np.isfinite(self.days).all(),
            "missing or invalid daily series",
        )
        verify(self.days[0, 7] > 0 and not self.days[1:, 7].any(), "one cold establishment only")
        hybrid_run.audit(self.days, 0.0)


def route(identity, compact, native, preflight=()):
    """Both callbacks are bound to immutable cold inputs. No state is passed between them.

    compact() returns (Series, checked_pair) after verifying all input pins
    and recomputing the original gates, or raises OutOfDomain. None in place
    of the pair means unverified.
    native() must provide an independent, verified, all-year full JAX Series.
    """
    events = list(preflight)
    if not events:
        try:
            candidate, gates = compact()
        except OutOfDomain as exc:
            events.append(exc.event)
        else:
            candidate.check("compact", identity)
            if gates is not None:
                verify(isinstance(gates, dict) and gates.get("input_identity") == identity, "unbound pair")
            events = pair_events(gates)
            if not events:
                return candidate, []
    verify(all(isinstance(e, Event) for e in events), "invalid domain evidence")
    complete = native()
    complete.check("full_jax", identity)
    return complete, events


def context_events(ctx, hydrology, texture):
    """Screen effective native switches *before* bridge_cold_column.admit.

    Empty means continue the existing strict admission, never skip it. This
    deliberately uses the active hydrology flags, not the text PEAT_HYDRO or
    READ_TIDE, which are not equivalent to active peat/tidal water transport.
    """
    from jax_orchidee.driver.init import parse_run_def_bool
    from research.monthly_coarse_graining.multisoil_common import CLASSES

    verify(type(texture) is int or isinstance(texture, np.integer), "invalid USDA type")
    verify(1 <= texture <= 12, "invalid USDA code")
    events = []
    if texture not in CLASSES:
        events.append(Event("configuration", "texture", details={"usda": int(texture)}))
    if not parse_run_def_bool(ctx.run_def_values["OK_FREEZE_THERMIX"]):
        events.append(Event("configuration", "disabled_freeze_thermix"))
    vegetation = ctx.first_step_bundle.vegetation
    if not np.array_equal(vegetation.veget_max, [[0] * 13 + [1]]) or not np.array_equal(
        vegetation.soiltile, [[0, 0, 0, 1, 0, 0]]
    ):
        events.append(Event("configuration", "pft_or_soil_tile"))
    for flag in (
        "hydrol_tides",
        "hydrol_do_ponds",
        "hydrol_soil_peat_hydro",
        "thermosoil_satsoil",
        "hydrol_agri_peat",
        "peat_occur",
        "dyn_peat",
        "stomate_ok_dgvm",
    ):
        if getattr(ctx, flag):
            events.append(Event("configuration", flag))
    for flag in (
        "ok_freeze_cwrr",
        "hydrol_dyn_nroot_larix",
        "hydrol_ok_leak",
        "ok_explicitsnow",
        "fire_disable",
        "rough_dyn",
    ):
        if not getattr(ctx, flag):
            events.append(Event("configuration", "disabled_" + flag))
    for name, values, lower, upper in (
        ("snow_depth", hydrology.explicit_snow.snowdz, 0, np.inf),
        ("snow", hydrology.snow, 0, np.inf),
        ("snow_nobio", hydrology.snow_nobio, 0, np.inf),
        ("frozen_water", hydrology.profil_froz_hydro_ns, 0, 1),
        ("imposed_water_table", hydrology.zwt_force, -np.inf, np.inf),
        ("drainage", hydrology.free_drain_coef, 0, np.inf),
    ):
        x = np.asarray(values)
        verify(x.size and np.isfinite(x).all() and (x >= lower).all() and (x <= upper).all(), "invalid " + name)
        if name == "imposed_water_table":
            supported = x.min() >= 1e19
        else:
            supported = (x == (1 if name == "drainage" else 0)).all()
        if not supported:
            events.append(Event("initial", name))
    return events


def forcing_events(clock, air, snow):
    """Check before compact_driver.validate drops precip_snow. A cold driver does not prove frozen soil."""
    clock, air, snow = map(np.asarray, (clock, air, snow))
    verify(
        clock.ndim == 2
        and clock.shape[1] == 48
        and clock.size
        and air.shape == snow.shape == clock.shape
        and clock.dtype.kind in "iu"
        and air.dtype == snow.dtype == np.float64
        and np.isfinite(air).all()
        and np.isfinite(snow).all()
        and (air > 0).all()
        and (snow >= 0).all(),
        "invalid forcing",
    )
    verify(
        clock.flat[0] >= 1
        and clock.flat[-1] <= 876000
        and (clock.flat[0] - 1) % 48 == 0
        and (np.diff(clock.ravel()) == 1).all(),
        "clock gap",
    )
    events = []
    for reason, mask, values in (("cold_air", air <= 273.15, air), ("snowfall", snow > 0, snow)):
        if mask.any():
            i = np.argmax(mask)
            events.append(Event("forcing", reason, int(clock.flat[i]), dict(value=float(values.flat[i]))))
    return sorted(events, key=lambda e: e.clock)


def profile_event(profile, prior_clock, *, phase="exit"):
    """Check every retained level and slot, including bare-ground heat coefficients."""
    from jax_orchidee.sechiba import thermosoil as th

    a = np.asarray(profile)
    verify(a.ndim == 4 and a.shape[1:] == (1, 32, 2) and a.size, "profile axes")
    threshold = float(th.ZERO_CELSIUS + th.FR_DT / 2)
    low = a.min(axis=(1, 2, 3))
    invalid = (low <= threshold) | ~np.isfinite(low) | ~np.isfinite(a.max(axis=(1, 2, 3)))
    if not invalid.any():
        return None
    i = int(np.argmax(invalid))
    verify(np.isfinite(a[i]).all() and low[i] > 0, "invalid thermal state")
    affected = [
        dict(level=int(j + 1), pft=(1, 14)[slot], K=float(a[i, 0, j, slot]))
        for j, slot in np.argwhere(a[i, 0] <= threshold)
    ]
    return Event(
        "runtime",
        "soil_temperature",
        prior_clock + i + 1,
        dict(
            phase=phase,
            threshold_K=threshold,
            minimum_K=float(low[i]),
            affected=affected,
        ),
    )


def phase_extent(heat_min, last_temperature, last_ice, year):
    """No release for a frozen core or an icy December handoff.

    The source phase laws still run at their original thresholds. The
    observational envelope is assessed on the simulated profiles, not air.
    """
    from jax_orchidee.sechiba import thermosoil as th

    low, profile, ice = map(np.asarray, (heat_min, last_temperature, last_ice))
    verify(
        low.shape == (365,)
        and profile.shape == (1, 32, 2)
        and ice.shape == (11,)
        and np.isfinite(low).all()
        and np.isfinite(profile).all()
        and (low > 0).all()
        and (profile > 0).all()
        and ((ice >= 0) & (ice <= 1)).all(),
        "invalid annual phase observations",
    )
    cold = np.flatnonzero(low <= th.ZERO_CELSIUS)
    if len(cold):
        d = int(cold[0])
        raise OutOfDomain(
            Event("runtime", "soil_at_or_below_zero", details=dict(year=year, day=d + 1, minimum_K=float(low[d])))
        )
    if profile.min() <= th.ZERO_CELSIUS + th.FR_DT / 2 or ice.max() > 0:
        raise OutOfDomain(
            Event(
                "runtime",
                "icy_year_boundary",
                (year - 1960) * 17520,
                dict(year=year, minimum_K=float(profile.min()), max_ice=float(ice.max())),
            )
        )


def pair_events(pair):
    """Called only after receipt, identity, closure and gate recomputation."""
    if pair is None or not pair["full"] or pair["through"] != 2010:
        return [Event("pair", "unverified")]
    daily = pair["daily"]
    verify(
        daily["passed"] == (daily["over_days"] == daily["zero_mismatch"] == 0 and daily["max_abs"] <= 1e-8),
        "inconsistent daily gate",
    )
    verify(daily["days"] == 18250 and list(pair["annual"]) == list(map(str, range(1961, 2011))), "pair coverage")
    events = []
    if not daily["passed"]:
        events.append(
            Event(
                "pair",
                "daily",
                details={k: daily[k] for k in ("over_days", "zero_mismatch", "first_failed_day", "max_abs")},
            )
        )
    for phase in ("step1", "day1"):
        if pair["origin"][phase]["beyond"]:
            events.append(Event("pair", phase, 1 if phase == "step1" else 48))
    failures = {
        year: {p: sorted(row[p]["failed"]) for p in ("january", "state") if row[p]["beyond"]}
        for year, row in pair["annual"].items()
        if row["january"]["beyond"] or row["state"]["beyond"]
    }
    if failures:
        events.append(Event("pair", "state", details=failures))
    verify(pair["native_match"] == (not events), "inconsistent physical gate")
    if not pair["trace_and_regression"]:
        events.append(Event("pair", "instrumentation"))
    verify(pair["passed"] == (not events), "inconsistent admission gate")
    return events
