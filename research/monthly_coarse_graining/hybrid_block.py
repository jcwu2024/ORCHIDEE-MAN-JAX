"""Traceable PFT14 hybrid on consecutive later days, including real intraday feedback.

Follows orchestration._paper_compiled_later_day_block_executable (12835–13064),
which is already lowered in the delivery and cannot be passed directly to AD.
One host call admits the native source clock and builds the forcing and weather
views together. The loss reads model outputs only after the simulation.
"""

from contextlib import nullcontext
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.driver import orchestration as d

from .coupled_horizon_adapter import day_weather, installed
from .delivery_capture import NAMES, SLOW, verify
from .retained_joint import block
from .retained_joint_gradient import scaled_parameters
from .water_decoder import weather_code

OBSERVABLES = (*NAMES, "resp_maint", "resp_growth")


class Inputs(NamedTuple):
    state: object
    forcing: object
    numbers: object
    parameters: object
    water: object
    land: object
    restart: object
    season: object
    exchange: object
    met: object


def admit(config, context, state, year, days):
    """Build exactly the ordinary block and both atmospheric views from one source."""
    verify(1 <= days <= 364 and int(state.tstep) == 47, "expected day-one packet")
    args, opts = block(config, context, state, year, days)
    initial, forcing, numbers = args[:3]
    d._validate_compiled_source_clock_series(context, initial, forcing, whole_days=True)
    np.testing.assert_array_equal(numbers, np.arange(2, days + 2))
    met = np.stack([day_weather(jax.tree.map(lambda a: a[i], forcing)) for i in range(days)])
    verify(met.shape == (days, 48, 13) and np.isfinite(met).all(), "weather")
    return Inputs(*args, met), opts


def observations(result):
    """Flux g C/m²/day, stocks Mg dry matter/ha, respiration g C/m²/day."""
    output = result.daily_modelout.modelout
    slow = result.day_end_state.fields_by_component[SLOW]
    daily = [getattr(output, k + "_model")[0, 13] for k in NAMES]
    daily.extend(jnp.sum(slow[k][0, 13]) for k in OBSERVABLES[4:])
    return jnp.stack(daily)


def evaluator(config, options, *, remat=False, readout=observations):
    """Return a pure staged function of weights, physical scales, initial packet and forcing.

    Like the ordinary block, only the static template uses year=1961 and
    start_tstep=48. Actual date, day of year and half-hour are dynamic.
    The temporary hook is active during JAX tracing only. Compile different
    architectures in separate processes, without concurrent driver traces.
    """
    context = options["context"]
    tables = options["prebound_hydrol_runtime_static_tables"]
    imin, imax = int(tables.mineral.imin), int(tables.mineral.imax)
    provenance = context.first_step_restart_state.stomate_readstart.season_state.provenance
    dispatch = dict(options["daily_carbon_dispatch"])
    hash(tuple(sorted(dispatch.items())))

    def predict(p, q, norm, data):
        parameters = scaled_parameters(data.parameters, q)
        verify((p is None) == (norm is None) and q.shape == (4,), "hybrid inputs")
        code = None if p is None else weather_code(p, norm, data.met)
        spec = data.state.spec

        def day(state, row):
            forcing, number, encoded = row
            clock = forcing.source_clock
            checkify.check(jnp.all(clock.local_tstep == (number - 1) * 48 + jnp.arange(48)), "day clock")
            checkify.check(clock.istp[0] == state.source_clock_runtime.last_applied_istp + 1, "source continuity")
            hook = nullcontext() if p is None else installed(p, norm, encoded_day=encoded)
            with hook:
                result = d.paper_1961_driver_later_day_runtime_result(
                    config,
                    previous_state=state,
                    day_index=2,
                    year=1961,
                    start_tstep=48,
                    used_run_def_path=context.run_def_path,
                    prepared_context=context,
                    module_jit=True,
                    diffuco_local_jit=True,
                    use_static_jit_daily_carbon=False,
                    prebuild_day_payloads=True,
                    use_compiled_sechiba_day=True,
                    prebound_hydrol_runtime_static_tables=d._hydrol_runtime_static_tables_from_compiled_arrays(
                        data.water, imin=imin, imax=imax
                    ),
                    materialize_compiled_entries=False,
                    outer_compiled_daily_carbon_dispatch=dispatch,
                    compiled_forcing_series=forcing,
                    model_day_number=number,
                    compiled_stomate_parameter_values=parameters,
                    compiled_landpoint_payload=data.land,
                    compiled_stomate_restart_template=data.restart,
                    compiled_stomate_season_template=d.StomateRestartSeasonState(**data.season, provenance=provenance),
                    compiled_diffuco_parameter_values=data.exchange,
                )
            packet = result.day_end_state
            values = tuple(
                tuple(packet.fields_by_component[c][k] for k in names)
                for c, names in zip(spec.components, spec.field_names_by_component, strict=True)
            )
            next_state = d.DriverFastStateBundle(packet.tstep, values, spec, packet.source_clock_runtime)
            obs = readout(result)
            checkify.check(jnp.all(jnp.isfinite(obs)), "invalid daily outputs")
            return next_state, obs

        body = jax.checkpoint(day, prevent_cse=False) if remat else day
        return jax.lax.scan(body, data.state, (data.forcing, data.numbers, code))

    return predict


def objective(predict):
    def evaluate(p, q, norm, data, target, scale):
        last, out = predict(p, q, norm, data)
        verify(out.shape == target.shape and scale.shape == out.shape[1:], "target shape")
        return 0.5 * jnp.mean(jnp.square((out - target) / scale)), (last, out)

    return evaluate
