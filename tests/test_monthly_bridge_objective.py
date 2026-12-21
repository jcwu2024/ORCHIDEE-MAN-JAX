import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import bridge_objective as b
from research.monthly_coarse_graining import daily_boundary, daily_joint, root_replay, rooted_boundary


def replay_numpy(initial, profile, wet=None):
    """Independent numerical implementation of warm USDA2 root carry and supply."""
    n = len(profile)
    roots = np.empty_like(profile)
    supply = np.empty((n, 48), dtype=np.float64)
    growth = np.empty_like(supply)
    gate = np.empty_like(supply) if wet is not None else None
    ending = np.array(initial)
    pcent = float(root_replay.PCENT)
    for d in range(n):
        if d % 365 == 0:
            ending = np.array(initial)
        for t in range(48):
            row = profile[d, t]
            if wet is not None:
                gate[d, t] = max(wet[d, t, i] for i in range(11) if ending[i] > 0)
            stress = np.clip(row / pcent, 0.0, 1.0)
            stress[0] = 0.0
            proposed = np.array([s if r > 0 else 0.0 for r, s in zip(ending, stress, strict=True)])
            total = proposed.sum()
            if total > 0:
                ending = proposed / total
            roots[d, t] = ending
            supply[d, t] = np.dot(ending, stress)
            growth[d, t] = np.dot(ending, row)
    return roots, supply, growth, gate


def annual_margin_numpy(wet, gate):
    result = np.empty((len(wet), 11))
    for d in range(len(wet)):
        if d % 365 == 0:
            worst = np.full(11, -np.inf)
        for t in range(48):
            worst = np.maximum(worst, np.minimum(-wet[d, t], gate[d, t]))
        result[d] = worst
    return result


def test_annual_support_matches_replay_and_retains_exact_zero_drop():
    initial = np.array([0.0, 0.2, 0.3, 0.5] + [0.0] * 7)
    wet = np.full((730, 48, 11), -1.2)
    wet[..., 1:4] = [1.2, 0.8, 0.6]
    # The first day is entirely dry, including an exact-zero joint gate.
    wet[0, :, 1:4] = [-0.4, -0.3, -0.2]
    wet[0, 7, 1] = 0.0
    # Later a zero layer with another wet layer disappears, forever this year.
    wet[1, 4, 1] = 0.0
    # The second layer disappears with a strictly positive removal margin.
    wet[4, 7, 2] = -0.5
    # Wet non-rooted layers cannot restore previously lost support.
    wet[5:365, :, 1:3] = 2.0
    wet[20, :, 3] = -0.7

    physical, _, _, gate = replay_numpy(initial, np.where(wet > 0, 0.4, 0.0), wet)
    score, actual = jax.jit(b.annual_support)(jnp.asarray(wet), jnp.asarray(gate), jnp.asarray(initial))
    np.testing.assert_array_equal(actual, physical[:, -1] > 0)
    np.testing.assert_allclose(score, annual_margin_numpy(wet, gate), rtol=0.0, atol=0.0)
    assert gate[0, 7] == 0.0 and actual[0, 1]
    assert score[1, 1] == 0.0 and not actual[1, 1]
    assert score[4, 2] > 0.0 and not actual[4, 2]
    assert not actual[364, 1] and not actual[364, 2]
    np.testing.assert_array_equal(actual[365], initial > 0)
    assert (score[365, 1:4] < 0).all()


def test_inlet_mask_uses_next_step_light_across_midnight_and_year_boundary():
    h = np.zeros((366, 48))
    sw = np.zeros_like(h)
    h[0, 47] = 0.1
    sw[1, 0] = 2e-8
    h[364, 47] = 0.1
    sw[365, 0] = 2e-8
    h[1, 5] = 1e-8
    sw[1, 6] = 2e-8
    h[1, 7] = 0.1
    sw[1, 8] = 1e-8
    h[365, 47] = 0.1
    expected = np.zeros_like(h, dtype=bool)
    expected[0, 47] = expected[364, 47] = True
    np.testing.assert_array_equal(b.inlet_mask(jnp.asarray(sw), jnp.asarray(h)), expected)
    np.testing.assert_array_equal(b.inlet_mask(jnp.zeros_like(sw), jnp.asarray(h)), False)


def make_target(n):
    initial = np.array([0.0, 0.3, 0.7] + [0.0] * 8)
    new_year = np.arange(n) % 365 == 0
    truth = np.zeros((n, 48, 11))
    truth[..., 1:3] = [0.12, 0.25]
    truth[0, 0] = 0.0
    truth[200, 8, 2] = 0.0
    truth[201, 17] = 0.0
    roots, h, g, _ = replay_numpy(initial, truth)
    fields = daily_boundary.Fields(h, np.full_like(h, 0.013), g, np.full_like(truth, 297.0), truth)
    target = daily_joint.Target(np.zeros((n, 6)), fields, np.zeros_like(roots[:, -1]), roots[:, -1])
    return jnp.asarray(initial), jnp.asarray(new_year), jax.tree.map(jnp.asarray, target), roots


@pytest.fixture(scope="module")
def case():
    initial, new_year, target, teacher = make_target(365)
    shape = target.end.shumdiag.shape
    wet = np.full(shape, -1.2)
    wet[..., 1:3] = [1.2, 0.8]
    wet[0, 1, 2] = -0.4
    amount = np.full(shape, 0.3)
    amount[..., 1:3] = [0.16, 0.39]
    profile = np.where(wet > 0, amount, 0.0)
    roots, h, g, gate = replay_numpy(initial, profile, wet)
    fields = daily_boundary.Fields(h, np.full_like(h, 0.0142), g, np.full_like(profile, 298.0), profile)
    pred = rooted_boundary.Prediction(fields, gate, wet, amount, np.zeros_like(roots[:, -1]), roots[:, -1])
    swdown = np.zeros(shape[:2])
    swdown[:, 1:25] = 100.0
    return initial, new_year, jnp.asarray(swdown), jax.tree.map(jnp.asarray, pred), target, teacher, 0.005


def test_teacher_replay_validates_every_half_hour_and_annual_reset():
    initial, new_year, target, expected = make_target(730)
    checked = jax.jit(checkify.checkify(b.teacher_roots))
    error, actual = checked(initial, new_year, target)
    error.throw()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(actual[0, 0], initial)  # Entirely dry; keep existing roots.
    assert actual[200, 7, 2] > 0 and actual[200, 8, 2] == 0
    assert actual[364, -1, 2] == 0 and actual[365, 0, 2] > 0


def huber_numpy(x):
    return np.where(np.abs(x) <= 1.0, 0.5 * x**2, np.abs(x) - 0.5)


def test_auxiliary_matches_independent_reduction_and_empty_window(case):
    initial, year, sw, pred, target, teacher, divisor = case
    checked = jax.jit(checkify.checkify(b.auxiliary))
    error, actual = checked(initial, year, sw, pred, target, divisor)
    error.throw()
    score = annual_margin_numpy(np.asarray(pred.wet), np.asarray(pred.logit))[:, np.asarray(initial) > 0]
    labels = np.asarray(target.roots)[:, np.asarray(initial) > 0] == 0
    support = (np.logaddexp(0.0, score) - labels * score).mean()
    h = np.asarray(target.end.humrel).ravel()
    light = np.r_[np.asarray(sw).ravel()[1:] > 1e-8, False]
    mask = ((h > 1e-8) & light).reshape(sw.shape)
    loss = huber_numpy((np.asarray(pred.amount) - np.asarray(target.end.shumdiag)) / 0.20)
    weighted = (teacher * loss).sum(axis=-1)
    humidity = huber_numpy(np.asarray((pred.end.qsurf - target.end.qsurf) / divisor))
    assert mask[0, 1] and pred.wet[0, 1, 2] < 0 and teacher[0, 1, 2] > 0
    np.testing.assert_allclose(actual, [support, weighted[mask].mean(), humidity[mask].mean()], rtol=1e-12)

    error, empty = checked(initial, year, jnp.zeros_like(sw), pred, target, divisor)
    error.throw()
    np.testing.assert_allclose(empty, [support, 0.0, 0.0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("field", ["roots", "negative", "humrel", "growth", "calendar", "prediction"])
def test_auxiliary_rejects_inconsistent_teacher_or_prediction(case, field):
    initial, year, sw, pred, target, _, divisor = case
    if field == "roots":
        # The added weight is numerically close but creates a physically absent root.
        target = target._replace(roots=target.roots.at[0, 10].set(1e-12))
    elif field == "negative":
        target = target._replace(roots=target.roots.at[0, 10].set(-1e-12))
    elif field in {"humrel", "growth"}:
        target = target._replace(end=target.end._replace(**{field: getattr(target.end, field).at[3, 4].add(1e-5)}))
    elif field == "calendar":
        year = year.at[5].set(True)
    else:
        pred = pred._replace(roots=pred.roots.at[1, 2].set(1e-12))
    error, _ = jax.jit(checkify.checkify(b.auxiliary))(initial, year, sw, pred, target, divisor)
    messages = {"calendar": "B5 calendar", "prediction": "B5 predicted support mismatch"}
    assert messages.get(field, "B5 teacher root or supply mismatch") in error.get()


def test_auxiliary_gradients_match_centered_finite_differences(case):
    initial, year, sw, pred, target, _, divisor = case

    def changed(theta):
        # Changing the unique decisive logit keeps the Boolean gate and actual
        # root supports fixed in this smooth neighborhood. Layer 2 is absent
        # from the predicted roots after the loss, so its conditional amount
        # can vary without altering the carried roots.
        wet = pred.wet.at[0, 1, 2].add(theta[0])
        amount = pred.amount.at[..., 2].add(theta[1])
        end = pred.end._replace(shumdiag=jnp.where(wet > 0, amount, 0.0), qsurf=pred.end.qsurf + theta[2])
        return b.auxiliary(initial, year, sw, pred._replace(wet=wet, amount=amount, end=end), target, divisor)

    checked = checkify.checkify(changed)
    zero = jnp.zeros(3, dtype=jnp.float64)
    error, _ = jax.jit(checked)(zero)
    error.throw()
    value = jax.jit(lambda theta: checked(theta)[1])
    jac = jax.jit(jax.jacrev(lambda theta: checked(theta)[1]))(zero)
    steps = np.array([1e-5, 1e-5, 1e-6])
    numerical = []
    for i, step in enumerate(steps):
        delta = zero.at[i].set(step)
        numerical.append(np.asarray((value(delta) - value(-delta)) / (2.0 * step)))
    np.testing.assert_allclose(jac, np.stack(numerical, axis=1), rtol=1e-7, atol=1e-8)
    assert np.isfinite(jac).all()
    assert (np.abs(np.diag(jac)) > 1e-3).all()
    np.testing.assert_allclose(jac - jnp.diag(jnp.diag(jac)), 0.0, atol=1e-12)
