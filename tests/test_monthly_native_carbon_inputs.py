"""Lightweight checks for native conditional daily carbon inputs."""

from types import SimpleNamespace

import numpy as np
import pytest

from jax_orchidee.sechiba.hydrol import hydrol_layer_moisture_content
from research.monthly_coarse_graining.native_carbon_inputs import (
    NativeStart,
    build_daily_inputs,
    daily_mean,
    depth_weights,
    layer_content,
    memory,
    soil_humidity,
)


def test_native_humidity_uses_source_layer_content_and_low_water_gate():
    dz = np.array([0., 1., 2., 4.])
    x = np.array([[.2, .3, .4, .35], [.2, .3, .4, .35]])
    reference = np.asarray(hydrol_layer_moisture_content(x, dz))
    np.testing.assert_allclose(layer_content(x, dz), reference, atol=1e-14, rtol=0)
    mcs, mcf, mcw = (np.full(2, a) for a in (.45, .32, .15))
    smw = layer_content(np.full_like(x, .15), dz)
    sms = layer_content(np.full_like(x, .45), dz)
    expect = np.clip((reference - smw) / (sms - smw), 0, 1) * (.45 - .15) / (.32 - .15)
    actual = soil_humidity(x, dz, np.array([False, True]), mcs, mcf, mcw)
    np.testing.assert_allclose(actual[0], np.clip(expect[0], 0, 1))
    np.testing.assert_array_equal(actual[1], 0)


def test_daily_fold_and_memory_follow_original_update_order():
    half_hours = np.arange(2 * 48).reshape(2, 48)
    np.testing.assert_allclose(daily_mean(half_hours), [23.5, 71.5], rtol=0, atol=1e-12)
    values = np.array([.7, .3, .1])
    first = memory(0.0, values, 7, empty=True)
    np.testing.assert_allclose(first, [.7, (.7 * 6 + .3) / 7, (((.7 * 6 + .3) / 7) * 6 + .1) / 7])
    continued = memory(.5, values, 7, empty=False)
    np.testing.assert_allclose(continued[0], (.5 * 6 + .7) / 7)
    weights = depth_weights(np.linspace(.01, 2, 11), .8)
    np.testing.assert_allclose(weights.sum(), 1)


def test_native_inputs_admit_exact_clock_and_reject_bad_clock():
    diaglev = np.linspace(.01, 2, 11)
    soil = SimpleNamespace(mcs_mineral=np.array([.45]), mcf_mineral=np.array([.32]), mcw_mineral=np.array([.15]))
    start = NativeStart(np.ones(21), .7, np.full(11, 300.), np.ones(11), False, 48)
    params = np.array([60., .02, .25, 20.])
    shape = (1, 48)
    frames = {k: np.ones(shape) for k in
              ("gpp", "veget", "veget_max", "vegtot", "lai", "vcmax", "njsc")}
    frames.update(istp=np.arange(49, 97).reshape(shape), t2m=np.full(shape, 300.),
                  dt_days=np.full(shape, 1 / 48), mcs=np.full(shape, .45),
                  slow_water=np.full(shape, .7), vegstress=np.full(shape, .7),
                  liquid=np.full((*shape, 11), .32), stempdiag=np.full((*shape, 11), 300.),
                  under=np.zeros(shape, bool), peat_hydro=np.zeros(shape, bool), doponds=np.zeros(shape, bool),
                  dz=np.broadcast_to(np.r_[0., np.ones(10)], (*shape, 11)),
                  zz=np.broadcast_to(np.arange(11), (*shape, 11)),
                  areas=np.broadcast_to([0, 0, 0, 1, 0, 0], (*shape, 6)),
                  mask=np.broadcast_to([0, 0, 0, 1, 0, 0], (*shape, 6)))
    frames["njsc"] = frames["njsc"].astype(int)
    built = build_daily_inputs(frames, start, soil, diaglev, params)
    np.testing.assert_allclose(built.forcing, [[48, 26.85, 26.85, .7]], atol=1e-10)
    frames["istp"] = frames["istp"] + 1
    with pytest.raises(AssertionError):
        build_daily_inputs(frames, start, soil, diaglev, params)
