import jax
import numpy as np

from research.monthly_coarse_graining import bridge_soil_day as day
from research.monthly_coarse_graining import bridge_soil_eval as e
from research.monthly_coarse_graining import daily_boundary as net


def test_next_light_preserves_the_source_step_at_a_day_seam():
    sw = np.zeros((2, 48))
    sw[1, 0] = 10
    light = e.next_light(sw)
    assert light[0, 47] and light.sum() == 1 and not light[-1, -1]


def test_independent_root_replay_partial_and_fully_dry():
    roots = np.zeros((2, 11))
    roots[:, 1:3] = 0.5
    profile = np.zeros((2, 48, 11))
    profile[0, 0, 1] = 0.4
    profile[0, 1, 2] = 1.0
    end, h, growth = e.root_replay(roots, profile)
    assert end[0, 1] == 1 and end[0, 2] == 0
    np.testing.assert_array_equal(end[1], roots[1])
    assert h[0, 0] == 0.5 and growth[0, 0] == 0.4
    assert h[0, 1] == 0 and growth[0, 1] == 0
    assert not h[1].any()


def test_rollout_uses_prior_states_and_matches_masked_pairs():
    p = day.initialize(43)
    norm = day.normalization(dict(weather_center=np.zeros(13), weather_divisor=np.ones(13)))
    n = 3
    weather = np.zeros((n, 48, 13))
    code = net.encode(p, norm, weather)
    roots = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    initial = e.State(np.full(11, 0.1), roots, np.array(0.1))
    year = np.array([True, False, True])
    plant = np.zeros((n, 8))
    plant[:, -1] = year
    teacher = e.State(
        np.vstack((initial.mc, np.full(11, 0.3), np.full(11, 0.2))),
        np.vstack((roots, np.r_[0.0, 1.0, np.zeros(9)], np.r_[0.0, 1.0, np.zeros(9)])),
        np.array([0.1, 0.3, 0.6]),
    )
    fn = jax.jit(e.rollout)
    first_code = jax.tree.map(lambda x: x[0], code)
    for carry in (True, False):
        first = jax.device_get(e.single(p, first_code, plant[0], initial, carry))
        outputs = {}
        for condition, (water, root) in e.CONDITIONS.items():
            pred, used = jax.device_get(fn(p, code, plant, initial, teacher, year, roots, carry, water, root))
            proof = e.verify_rollout(pred, used, first, initial, teacher, year, roots, water, root)
            assert proof["year_resets"] == 2 and proof["root_support_reactivation"] == 0
            np.testing.assert_array_equal(used.roots[2], roots)
            np.testing.assert_array_equal(used.h[2], teacher.h[2] if root else pred.h[1, -1])
            np.testing.assert_array_equal(used.mc[2], teacher.mc[2] if water else pred.mc[1])
            outputs[condition] = pred
        if not carry:
            assert e.compare_output(outputs["day"], outputs["root"], exact=True)["max_abs"] == 0
            assert e.compare_output(outputs["water"], outputs["free"], exact=True)["max_abs"] == 0


def test_response_and_level_windows_use_same_emitting_steps(monkeypatch):
    monkeypatch.setattr(e, "WINDOWS", {"early": slice(0, 1), "late": slice(1, 2), "full": slice(0, 2)})
    shape = (2, 48)
    truth = e.Output(
        np.zeros(shape),
        np.zeros(shape),
        np.zeros((*shape, 11)),
        np.ones((2, 11)) * 0.1,
        np.tile(np.r_[0, 1, np.zeros(9)], (2, 1)),
    )
    h = np.zeros(shape)
    h[0, 47] = 0.5
    pred = truth._replace(h=h)
    sw = np.zeros(shape)
    sw[1, 0] = 1
    light = e.next_light(sw)
    raw = e.packet(truth, pred)
    levels, _ = e.level_rows({}, truth, raw, light)
    early = next(r for r in levels if (r["window"], r["variable"], r["period"]) == ("early", "h", "lit"))
    late = next(r for r in levels if (r["window"], r["variable"], r["period"]) == ("late", "h", "lit"))
    assert early["mae"] == 0.5 and early["count"] == 1 and early["zero_switch"] == 1
    assert late["mae"] is None and late["count"] == 0
    rows = e.change_rows({}, truth.h, pred.h, truth.h, truth.h, light)
    lit = [r for r in rows if r["period"] == "lit"]
    assert [r["error_abs"] for r in lit] == [0.5, None, 0.5]
