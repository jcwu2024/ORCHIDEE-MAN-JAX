import jax
import numpy as np

from research.monthly_coarse_graining import bridge_soil_consistency as c


def test_nodal_water_source_shapes_and_roundoff():
    mc = np.full((8, 11), 0.08)
    mc[1, 0] = 0.05  # mixed
    mc[2] = 0.05  # uniform dry
    mc[3] = 0.05
    mc[3, 0] = 0.04  # nonuniform dry
    mc[4] = 0.05
    mc[4, 0] = np.nextafter(0.05, 0)  # roundoff within uniform dry
    mc[5] = c.WILT
    mc[5, 0] = np.nextafter(c.WILT, 0)  # roundoff at wilt
    mc[6, 0] = 0
    mc[7, 0] = 0.42
    result = c.moisture_shape(mc)
    np.testing.assert_array_equal(result["source_shape"], [1, 0, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(result["source_shape_tol"], [1, 0, 1, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(result["dry_nonuniform"], [0, 0, 0, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(result["dry_nonuniform_exact"], [0, 0, 0, 1, 1, 0, 0, 0])


def native_grid():
    dz = np.r_[0.0, (2000.0 / (2**10 - 1)) * 2.0 ** np.arange(10)]
    dh = (dz + np.r_[dz[1:], 0.0]) / 2.0
    return c.Grid(dz, dh, np.cumsum(dz))


def test_static_stress_uses_actual_end_roots_and_dynamic_rule_retains_all_dry():
    grid = native_grid()
    roots = np.zeros(11)
    roots[[1, 10]] = [0.7, 0.3]
    mixed = np.r_[np.full(5, 0.03), np.full(6, 0.10)]
    dry = np.full(11, 0.03)
    wet = np.full(11, 0.10)
    actual = jax.device_get(
        jax.jit(jax.vmap(c.physical_end, in_axes=(0, 0, 0, None)))(
            np.stack([mixed, dry, wet]), np.tile(roots, (3, 1)), np.tile(roots, (3, 1)), grid
        )
    )
    np.testing.assert_allclose(actual["h"], [0.3, 0, 1.0], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(actual["own_roots"][0], np.r_[np.zeros(10), 1])
    np.testing.assert_array_equal(actual["own_roots"][1], roots)
    np.testing.assert_array_equal(actual["own_roots"][2, [1, 10]], [0.5, 0.5])
    np.testing.assert_array_equal(actual["own_roots"], actual["true_roots"])
    assert not np.any(actual["profile"][1])


def test_end_gates_resolve_small_positive_and_c3_threshold_separately():
    ref = dict(
        h=np.array([0.0, c.GATE, np.nextafter(c.GATE, np.inf), 1.0]),
        growth=np.array([0.0, 1.0]),
        profile=np.array([[0.0, 1.0]]),
        own_roots=np.array([[0.0, 1.0]]),
    )
    actual = dict(ref, h=np.array([1e-20, np.nextafter(c.GATE, np.inf), c.GATE, np.nextafter(1.0, 0.0)]))
    _, gates = c.end_checks(ref, actual)
    assert gates["h_zero"]["mismatch"] == 1
    assert gates["h_C3"]["mismatch"] == 2
    assert gates["h_full"]["mismatch"] == 1
    assert gates["h_C3"]["max_threshold_distance"] == np.nextafter(c.GATE, np.inf) - c.GATE


def test_aggregate_requires_complete_arms_and_weights_sites_equally():
    entries = []
    for site, value, count in [("A", 1, 5), ("B", 2, 5), ("C", 100, 4)]:
        for arm in c.archive.ARMS[:count]:
            entries.append(
                dict(
                    mode="carry",
                    seed=43,
                    condition="free",
                    window="early",
                    site=site,
                    arm=arm,
                    internal_mae=value,
                    internal_mae_light=None if site == "A" else value,
                )
            )
    sites, summary = c.summarize(entries)
    assert len(sites) == 2
    assert summary[0]["internal_mae"] == 1.5
    assert summary[0]["internal_mae_light"] == 2
    assert summary[0]["internal_mae_light_sites"] == 1
