import jax
import numpy as np

from research.monthly_coarse_graining import bridge_nodes_eval as c


def sample(n=3):
    dz = np.r_[0.0, 2.0 ** np.arange(10)] * (2000 / 1023)
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    initial = c.b.State(np.full(11, 0.065), reset, np.array(0.5), np.zeros(c.b.HIDDEN))
    weather = np.zeros((n, 48, 13))
    plant = np.zeros((n, 8))
    plant[:, 0] = 1.0
    plant[:, 1] = 0.5
    plant[0, -1] = 1.0
    nodes = np.full((n, 48, 11), 0.064)
    nodes[1:] = 0.066
    ref = jax.device_get(c.diagnostic.replay(nodes, dz, reset, plant[:, -1] > 0))
    target = c.e.Output(ref.h, ref.growth, ref.profile, nodes[:, -1], ref.roots)
    teacher = c.e.previous(c.water_state(initial), target)
    return dz, initial, weather, plant, nodes, target, teacher


def test_day_and_free_retain_own_memory_and_match_first_day(monkeypatch):
    windows = dict(early=slice(0, 2), late=slice(2, 3), full=slice(0, 3))
    monkeypatch.setattr(c, "WINDOWS", windows)
    monkeypatch.setattr(c.e, "WINDOWS", windows)
    dz, initial, weather, plant, nodes, target, teacher = sample()
    norm = c.b.day.normalization(dict(weather_center=np.zeros(13), weather_divisor=np.ones(13)))
    p = c.b.initialize(c.b.day.initialize(43), 43)
    code = c.b.net.encode(p, norm, weather)
    first_code = jax.tree.map(lambda v: v[0], code)
    independent = jax.jit(c.independent_profile)
    free_fn, day_fn = jax.jit(c.rollout_free), jax.jit(c.rollout_day)
    for linked in (False, True):
        first_state, first = jax.device_get(c.b.decode(p, dz, first_code, plant[0], initial, initial.roots, linked))
        free = jax.device_get(free_fn(p, dz, code, plant, initial, initial.roots, linked))
        day = jax.device_get(day_fn(p, dz, code, plant, teacher, initial.memory, initial.roots, linked))
        for condition, (pred, entry, memory) in (("free", free), ("day", day)):
            proof = c.validate_prediction(
                pred,
                entry,
                memory,
                first_state,
                first,
                np.asarray(independent(pred.mc, dz)),
                initial,
                teacher,
                plant,
                initial.roots,
                linked,
                condition,
            )
            assert proof["diagnostic"]["support_mismatch"] == 0
            assert proof["memory"]["zero_initial"] and proof["memory"]["transitions"] == 2
            np.testing.assert_array_equal(entry.memory[1:], memory[:-1])
            assert np.any(memory != 0)
        np.testing.assert_array_equal(free[1].mc[1:], free[0].mc[:-1, -1])
        np.testing.assert_array_equal(day[1].mc, teacher.mc)
        np.testing.assert_array_equal(day[1].h, teacher.h)
        np.testing.assert_allclose(free[0].h[0], day[0].h[0], atol=1e-10, rtol=0)


def test_node_counts_and_response_moments_partition_all_elements(monkeypatch):
    windows = dict(early=slice(0, 1), late=slice(1, 2), full=slice(0, 2))
    monkeypatch.setattr(c, "WINDOWS", windows)
    teacher = np.full((2, 48, 11), 0.057)
    teacher[0, :, 4] = 0.06
    pred = teacher.copy()
    pred[0, :, 4] = 0.057
    pred[1] = 0.0569
    shape = (2, 48, 11)
    output = c.b.Output(
        pred,
        np.zeros((2, 11)),
        np.zeros((2, 48)),
        np.zeros((2, 48)),
        np.zeros(shape),
        np.zeros(shape),
        np.zeros(shape),
        np.zeros(shape),
        np.ones(shape),
        np.zeros(shape),
        np.zeros((2, 48)),
    )
    raw = c.node_packet(teacher, output)
    assert raw["node_classes"][2, 4, 2, 1] == 48
    assert raw["node_classes"][2, 4, 1, 0] == 48
    assert raw["node_classes"][2].sum() == 2 * 48 * 11
    np.testing.assert_array_equal(
        raw["node_shape_counts"][0] + raw["node_shape_counts"][1], raw["node_shape_counts"][2]
    )
    assert raw["node_shape_counts"][2, c.SHAPE_COUNTS.index("low")] == 48
    assert raw["node_shape_counts"][2, c.SHAPE_COUNTS.index("incompatible_source_shape")] == 0
    reference = c.response_moments(teacher, pred, teacher, teacher)
    np.testing.assert_allclose(reference[2, :, 2], (pred - teacher).sum(axis=(0, 1)), atol=1e-12)
    np.testing.assert_allclose(reference[2, :, 5], abs(pred - teacher).sum(axis=(0, 1)), atol=1e-12)
