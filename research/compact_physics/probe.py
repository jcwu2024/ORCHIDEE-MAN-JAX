"""Short checked Compact replays. The rejected scan is evidence only, never a restart."""

import numpy as np

from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining import compact_run as run
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining.delivery_capture import verify

from .domain import Event, OutOfDomain, profile_event


def sample(site, state, params, days):
    from research.monthly_coarse_graining import compact_model as model

    end, (rows, detail) = model.integrate(site, state, params, days, trace=True)
    energy, water, heat = detail[2:5]
    return end, rows, (heat.next_state.ptn, energy.temp_sol, energy.snow, energy.flood, water.feasible)


def detect(diagnostic, prior, air, initial):
    """Inspect only the prefix through the first rejected interval."""
    profile, surface, snow, flood, feasible = diagnostic
    n = air.size
    verify(profile.shape == (*air.shape, 1, 32, 2), "profile layout")
    ptn = profile.reshape(n, 1, 32, 2)
    verify(all(x.shape == air.shape for x in (surface, snow, flood, feasible)), "water/energy layout")
    events = []
    for name, mask in (
        ("surface_temperature", surface <= 273.15),
        ("snow_flux", snow != 0),
        ("flood_flux", flood != 0),
    ):
        if mask.any():
            events.append(Event("runtime", name, prior + int(np.argmax(mask)) + 1))
    first = min((e.clock - prior for e in events), default=n)
    heat = profile_event(ptn[:first], prior)
    if heat:
        events.insert(0, heat)
    stop = min((e.clock - prior for e in events), default=n)
    verify(feasible.ravel()[:stop].all(), "invalid physical water state")
    verify(all(np.isfinite(a.ravel()[:stop]).all() for a in (air, surface, snow, flood)), "nonfinite energy")
    if not events:
        return None
    event = min(events, key=lambda e: e.clock)
    i = stop - 1
    details = dict(
        **event.details,
        previous_min_K=float((ptn[i - 1] if i else initial).min()),
        air_K=float(air.flat[i]),
        surface_K=float(surface.flat[i]),
        day_of_year=((event.clock - 1) // 48) % 365 + 1,
        interval=i % 48 + 1,
        year=1961 + (event.clock - 1) // 17520,
    )
    return Event(event.stage, event.reason, event.clock, details)


def checked_block(site, state, params, days, cls):
    """Check a later-day block. Return diagnostic daily fields on success, no state on failure."""
    import jax
    from jax.experimental.checkify import JaxRuntimeError

    physical.check_texture(site, cls)
    start = int(state.clock)
    np.testing.assert_array_equal(days.end_clock, start + 48 * np.arange(1, len(days.end_clock) + 1))
    np.testing.assert_array_equal(days.new_year, (days.end_clock - 48) % 17520 == 0)
    snow = np.asarray(site.snow["snowdz"])
    verify(np.isfinite(snow).all() and (snow >= 0).all(), "invalid snow depth")
    if snow.any():
        raise OutOfDomain(Event("runtime", "snow_depth", start + 1))
    initial = np.asarray(state.fast.thermal.ptn)
    entry = profile_event(initial[None], start, phase="entry")
    if entry:
        raise OutOfDomain(entry)
    fn = physical.bind2(sample) if cls == 2 else sample
    args = jax.device_put((site, state, params, days))
    exe, _ = run.compile_checked(fn, *args)
    error, (end, rows, trace) = jax.block_until_ready(exe(*args))
    try:
        error.throw()
    except JaxRuntimeError as exc:
        # checkify also reports nonfinite states, control failures and broken
        # budgets. Only classify a known guard with matching physical evidence.
        kind = str(exc).removesuffix(" (`check` failed)")
        known = {
            "new heat profile is outside warm branch": {"soil_temperature"},
            "unsupported water/energy transition": {"surface_temperature", "snow_flux", "flood_flux"},
        }
        if kind not in known:
            raise
        event = detect(jax.device_get(trace), start, np.asarray(days.air.temp_air), initial)
        if not event or event.reason not in known[kind]:
            raise
        raise OutOfDomain(event) from exc
    fields = package.flatten(jax.device_get(rows))
    audit = run.audit(fields, state, jax.device_get(end), start // 48 % 365, 1961 + start // 17520)
    return fields, audit
