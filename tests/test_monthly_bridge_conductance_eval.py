import jax
import numpy as np

from research.monthly_coarse_graining import bridge_conductance_eval as c


def samples(n=3, arms=2):
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    shape = (n, arms, 48)
    weather = np.zeros((n, 48, 13))
    plant = np.zeros((n, arms, 8))
    plant[0, :, -1] = 1
    first = c.b.First(
        np.ones((*shape, 11)),
        np.full((*shape, 11), 0.5),
        np.full(shape, 0.6),
        np.full(shape, 0.5),
        np.full(shape, 0.2),
        np.broadcast_to(np.arange(arms)[None, :, None], shape).astype(float),
    )
    x = c.b.Inputs(weather, plant, first, reset)
    y = c.b.Target(
        first.h, first.growth, first.amount, np.broadcast_to(reset, (n, arms, 11)), first.dq, np.zeros(shape)
    )
    return x, y


def test_synthetic_prediction_arm_independence_and_masked_first_day():
    x, y = samples()
    norm = c.day.normalization(dict(weather_center=np.zeros(13), weather_divisor=np.ones(13)))
    p = c.b.initialize(43)
    predict = jax.jit(c.b.predict)
    batch = jax.device_get(predict(p, norm, x, True))
    annual = np.array([True, False, False])
    for arm in range(2):
        inputs, _ = c.take_arm(x, y, arm)
        full = c.unpack(predict(p, norm, inputs, True))
        for a, other in zip(full, batch, strict=True):
            np.testing.assert_allclose(a, other[:, arm], atol=c.ATOL, rtol=0)
        first = c.unpack(predict(p, norm, c.first_day(inputs), True))
        proof = c.validate_prediction(full, x.reset, annual, first)
        assert proof["year_resets"] == 1 and proof["replay"]["h"]["gate_mismatch"] == 0
    full = c.unpack(predict(p, norm, inputs, False))
    first = c.unpack(predict(p, norm, c.first_day(inputs), False))
    masked = c.unpack(predict(p, norm, c.first_day(inputs, masked_control=True), False))
    assert c.validate_prediction(full, x.reset, annual, first, masked)["masked"]["max_abs"] == 0


def test_profile_response_packet_preserves_signed_and_absolute_differences(monkeypatch):
    monkeypatch.setattr(c, "WINDOWS", {"early": slice(0, 1), "late": slice(1, 2), "full": slice(0, 2)})
    shape = (2, 48, 11)
    target = np.ones(shape) * 0.3
    pred = target.copy()
    pred[0] += 0.2
    pred[1] -= 0.1
    values = c.profile_response(target, pred, target, target)
    np.testing.assert_allclose(values[2, :, 2], 48 * 0.1, atol=1e-12)
    np.testing.assert_allclose(values[2, :, 5], 48 * 0.3, atol=1e-12)
    np.testing.assert_allclose(values[0] + values[1], values[2], atol=1e-12)
