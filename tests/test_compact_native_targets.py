"""Clock and phase tests with synthetic records only."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.compact_physics import native_targets as labels


def fixture():
    n = 3
    steps = n * 48
    series = np.arange(steps + 1, dtype=float) / steps
    fast = NS(humrel=series[0], qsurf=series[0])
    column = NS(
        clock=17568,
        fast=fast,
        plant=NS(carbon=np.zeros(21), lai=1.0, vcmax=1.0, temp_growth=1.0, veget=1.0),
        inundation=1.0,
    )
    rows = dict(
        clock=column.clock + np.arange(1, steps + 1),
        humrel=series[:-1].copy(),
        exit_humrel=series[1:].copy(),
        qsurf=series[:-1].copy(),
        exit_qsurf=series[1:].copy(),
        growth=1 - series[1:],
        gpp=np.zeros(steps),
        **{k: np.ones(steps) for k in labels.DAWN},
    )
    for name in (*labels.PROFILE, "roots", "moisture"):
        rows[name] = np.repeat(series[1:, None], 11, axis=1)
    return rows, np.zeros((n, 10)), column


def test_exit_inputs_and_dusk_profiles():
    trace, daily, column = fixture()
    data, _ = labels.assemble(trace, daily, column)
    assert len(data) == 15 and data["growth"].shape == (3, 48)
    np.testing.assert_array_equal(data["growth"].ravel(), trace["growth"])
    assert not np.array_equal(data["growth"], data["humrel"])
    np.testing.assert_array_equal(data["next_humrel"], trace["exit_humrel"][47::48])
    np.testing.assert_array_equal(data["moisture"], trace["moisture"][47::48])
    np.testing.assert_array_equal(data["shumdiag"][:, 0], trace["shumdiag"][::48])


@pytest.mark.parametrize(
    "field", ["clock", "humrel", "exit_qsurf", "veget", "growth", "shumdiag", "gpp", "cohort", "NPP"]
)
def test_no_clock_repair_reseeding_shifting_or_invented_targets(field):
    trace, daily, column = fixture()
    if field == "cohort":
        daily[1, 7] = 1.0
    elif field == "NPP":
        daily[2, 1] = 0.1
    elif field in ("growth", "shumdiag"):
        trace[field] = trace[field][1:]
    else:
        trace[field][48] += 1
    with pytest.raises((ValueError, AssertionError)):
        labels.assemble(trace, daily, column)


def test_native_hook_uses_incoming_dryness_and_outgoing_stomate_stress():
    import jax

    from research.compact_physics import native_capture as capture

    old = NS(
        fields_by_component={
            "diffuco_previous_step_state": dict(humrel=np.full((1, 14), 0.75), qsurf=np.array([0.022])),
            capture.SLOW: dict(lai=np.ones((1, 14)), veget=np.full((1, 14), 0.63)),
        }
    )
    h = dict(
        mc=np.ones((1, 11, 6)),
        mcl=np.ones((1, 11, 6)),
        nroot=np.ones((1, 14, 11)),
        us=np.ones((1, 14, 6, 11)),
        profil_froz_hydro_ns=np.zeros((1, 11, 6)),
    )
    next_state = NS(
        fields_by_component={
            "diffuco_previous_step_state": dict(
                humrel=np.full((1, 14), 0.5), qsurf=np.array([0.013]), temp_sol=np.array([273.0])
            ),
            "hydrol_previous_step_state": h,
            "thermosoil_previous_step_state": dict(
                ptn=np.ones((1, 32, 14)), pcapa_en=np.ones((1, 32, 14)), soilflx=np.ones(1), soilcap=np.ones(1)
            ),
        }
    )
    entry = dict(
        humrel=np.full((1, 14), 0.125),
        gpp=np.zeros((1, 14)),
        shumdiag=np.ones((1, 11)),
        stempdiag=np.ones((1, 11)),
        snowdz=np.zeros((1, 3)),
    )
    result = NS(next_state=next_state, entry_payload=entry)
    controls = NS(assim_param=np.ones((1, 14, 1)), temp_growth=np.array([22.0]), control_inudate=np.array([0.7]))
    saved = []
    fn = capture.hook(lambda **kw: result, saved)
    assert fn(previous_state=old, source_clock=NS(istp=18528), compiled_diffuco_day_inputs=controls) is result
    static = NS(
        control_salinity=NS(payload={"control_salinity": np.array([0.6])}),
        control_inundation=NS(payload={"control_inudate": controls.control_inudate}),
        slowproc_derivvar_payload=dict(
            assim_param=controls.assim_param,
            temp_growth=controls.temp_growth,
            qsintmax=np.zeros((1, 14)),
            height=np.ones((1, 14)),
        ),
    )
    assert fn(previous_state=old, source_clock=NS(istp=18528), diffuco_day_static_cache=static) is result
    jax.effects_barrier()
    row, first = saved
    for key in row:
        np.testing.assert_array_equal(row[key], first[key], err_msg=key)
    assert row["humrel"] == 0.75 and row["exit_humrel"] == 0.5 and row["growth"] == 0.125
    assert row["qsurf"] == 0.022 and row["exit_qsurf"] == 0.013
    assert row["temp_growth"] == 22.0 and row["inundation"] == 0.7


def test_step_one_provenance_is_checked_without_modifying_state():
    from research.compact_physics.native_capture import SLOW, first_packet_digest

    text = ("source",) * 9

    def data(values, n=1.0):
        return NS(
            fields_by_component={
                SLOW: {"provenance": values[:4], "daily_accumulators": {"provenance": values[4:], "field": n}}
            }
        )

    packet = data(text)
    reference = first_packet_digest(packet)
    assert reference == first_packet_digest(data(text))
    assert packet.fields_by_component[SLOW]["daily_accumulators"]["provenance"] == text[4:]
    assert reference != first_packet_digest(data((*text[:-1], "another")))
    assert reference != first_packet_digest(data(text, 1.1))
    with pytest.raises(ValueError):
        first_packet_digest(data(text[:-1]))
    with pytest.raises(ValueError):
        first_packet_digest(data(text, float("nan")))


def test_pre_call_observer_checks_clock_and_actual_day_one_control_values():
    from research.compact_physics import native_dawn

    row = dict(
        humrel=np.full((1, 14), 0.38),
        qsurf=np.array([0.001]),
        lai=np.zeros((1, 14)),
        veget=np.ones((1, 14)),
        assim_param=np.full((1, 14, 1), 36.0),
        temp_growth=np.array([291.75]),
        control_inudate=np.array([0.8]),
    )
    report = NS(tstep=1, ready_for_next_state=True, enerbil=NS(diffuco_precall=NS(payload=row)))
    saved = []
    call = native_dawn.observe(lambda: report, saved)
    assert call() is report
    assert saved[0] == dict(
        clock=2, humrel=0.38, qsurf=0.001, lai=0.0, veget=1.0, vcmax=36.0, temp_growth=291.75, inundation=0.8
    )
    with pytest.raises(ValueError):
        call()
    report.tstep = 2
    row["control_inudate"] = np.array([0.72])
    call()
    assert saved[0]["inundation"] == 0.8 and saved[1]["inundation"] == 0.72


def test_extra_flux_metric_uses_the_native_scale_and_source_clock():
    from research.compact_physics import phase_trace

    native = dict(soilflx=np.array([0.0, 600.0, 3.0, 0.0]))
    test = dict(soilflx=native["soilflx"] + np.array([1e-8, 4e-8, 2e-8, 0.0]))
    result = phase_trace.metrics(native, test)
    assert result["beyond"] == 1 and result["flux_steps"] == [17571]
    assert result["peak_clock"] == 17570


def test_observer_compatibility_pins_are_year_specific():
    from research.compact_physics.native_check import PILOT_CAPTURE, check_capture

    current = {"sources": {"native_capture.py": "current"}}
    for year, pin in PILOT_CAPTURE.items():
        check_capture(dict(current, year=year), current)
        check_capture(dict(year=year, sources={"native_capture.py": pin}), current)
        for other in ("unreviewed", PILOT_CAPTURE[1962 if year == 1961 else 1961]):
            with pytest.raises(ValueError, match="capture version"):
                check_capture(dict(year=year, sources={"native_capture.py": other}), current)
    with pytest.raises(ValueError, match="capture version"):
        check_capture(dict(current, year=1963), current)
