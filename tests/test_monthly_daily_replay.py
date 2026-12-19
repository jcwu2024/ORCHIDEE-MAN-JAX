from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import daily_reduced as reduced
from research.monthly_coarse_graining.compact_driver import Days
from research.monthly_coarse_graining.daily_canopy import DailyCanopy
from research.monthly_coarse_graining.daily_replay import State, boundary, compare, replay


class Plant(NamedTuple):
    carbon: object
    lai: object
    veget: object
    vcmax: object
    temp_growth: object


class Record(NamedTuple):
    inundation: object
    clock: object


def test_replay_passes_historical_boundary_at_original_clock_with_own_canopy_and_tide(monkeypatch):
    # The real opening guard remains active. The synthetic annual transition
    # models a tide calculation from the *current* plant across two seams.
    def annual(site, state):
        return state._replace(inundation=state.inundation + state.plant.lai)

    def living(site, state, params, day, f):
        increment = f.humrel[0] + f.qsurf[0] + f.growth[-1] + f.stempdiag[-1, 0] + f.shumdiag[-1, 0]
        new = state.plant._replace(lai=state.plant.lai + increment)
        x = DailyCanopy(f.humrel, f.qsurf, f.humrel > 0.0)
        return new, Record(state.inundation, day.end_clock), x

    monkeypatch.setattr(reduced, "annual", annual)
    monkeypatch.setattr(reduced, "living", living)
    with jax.enable_x64():
        h = jnp.arange(144, dtype=jnp.float64).reshape(3, 48) / 10
        q = (h + 10) / 2
        growth = h * 0.1
        t = jnp.repeat((h + 290)[..., None], 11, axis=-1)
        soil = t / 300
        z = dict(
            humrel=h,
            qsurf=q,
            growth=growth,
            stempdiag=t,
            shumdiag=soil,
            next_humrel=jnp.full(3, 999.0),
            lai=jnp.full(3, 999.0),
            inundation=jnp.full(3, 999.0),
        )
        fields = boundary(z)
        one = jnp.asarray(1.0)
        state = State(Plant(jnp.zeros(21), one, one, one, one), jnp.asarray(0.0), jnp.asarray(0))
        days = Days(None, jnp.zeros((3, 48, 13)), jnp.array([True, False, True]), jnp.arange(1, 4) * 48)
        call = jax.jit(checkify.checkify(replay))
        err, (end, (_, daily, x, dawn)) = call(None, state, None, days, fields)
        err.throw()
        np.testing.assert_array_equal(x.gpp, h)
        np.testing.assert_array_equal(x.gsmean, q)
        inc = np.asarray(h[:, 0] + q[:, 0] + growth[:, -1] + t[:, -1, 0] + soil[:, -1, 0])
        lai = np.r_[1.0, 1.0 + np.cumsum(inc)]
        np.testing.assert_allclose(dawn["lai"], lai[:-1], rtol=1e-14)
        np.testing.assert_allclose(end.plant.lai, lai[-1], rtol=1e-14)
        np.testing.assert_allclose(daily.inundation, [1.0, 1.0, 1.0 + lai[2]], rtol=1e-14)
        np.testing.assert_array_equal(daily.clock, [48, 96, 144])
        err, _ = call(None, state, None, days._replace(end_clock=jnp.array([48, 97, 144])), fields)
        with pytest.raises(checkify.JaxRuntimeError, match="non-consecutive source clock"):
            err.throw()


def test_strict_raw_conductance_and_discrete_gates_are_reported():
    expected = dict(
        clock=np.array([48]),
        carbon=np.zeros((1, 21)),
        obs=np.ones((1, 6)),
        gpp=np.full((1, 48), 0.1),
        gsmean=np.full((1, 48), 1e6),
        active=np.ones((1, 48), dtype=bool),
    )
    current = {k: v.copy() for k, v in expected.items()}
    current["gsmean"][0, 1] += 1e-6
    current["active"][0, 0] = False
    current["carbon"][0, 3] = 1e-9
    result = compare(current, expected)
    assert result["failed"] == ["gsmean", "active"]
    assert result["checks"]["active"]["mismatches"] == 1
    assert result["checks"]["gsmean"]["count_over_abs"] == 1
    assert result["checks"]["gsmean"]["worst_index"] == (0, 1)
    assert result["checks"]["gsmean"]["relative_l2"] < 1e-11
    assert result["carbon_axes"][3] == 1e-9
