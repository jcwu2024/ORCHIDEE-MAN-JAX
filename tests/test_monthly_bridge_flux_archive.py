import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_flux_archive as b
from research.monthly_coarse_graining import bridge_water_balance as water
from research.monthly_coarse_graining import compact_audit, flux_replay, root_replay


def source_roots(profile, restart, reset, annual):
    """Use the retained source JAX scan to derive the test's independent day-end states."""

    def day(root, values):
        def step(roots, row):
            updated, (h, growth) = root_replay._step(roots, row)
            stress = jnp.clip(row / root_replay.PCENT, 0.0, 1.0).at[0].set(0.0)
            return updated, (updated * stress, h, growth)

        return jax.lax.scan(step, root, values)

    execute = jax.jit(day)
    roots, us, h, g = [], [], [], []
    carry = restart
    for rows, year in zip(profile, annual, strict=True):
        carry, (used, supply, growth) = execute(reset if year else carry, rows)
        roots.append(carry)
        us.append(used)
        h.append(supply)
        g.append(growth)
    return tuple(np.asarray(x) for x in (roots, us, h, g))


def test_source_root_resets_do_not_reset_the_preceding_step_us():
    restart = np.array([0.0, 0.0, 1.0] + [0.0] * 8)
    reset = np.array([0.0, 0.5, 0.5] + [0.0] * 8)
    initial_us = np.array([0.0, 0.0, 0.25] + [0.0] * 8)
    annual = np.array([True, False, True])
    profile = np.zeros((3, 48, 11))
    profile[..., 1:3] = [0.1, 0.4]
    profile[0, 0] = 0.0  # No wet member: retain annual roots, zero available uptake.
    profile[0, 1, 1] = 0.0  # Wet member remains; root in layer 1 is lost for the first year.
    roots, us, h, g = source_roots(profile, restart, reset, annual)
    mc = np.full_like(profile, 0.10)
    mc[0, :, 1] += 0.001
    mc[2, :, 2] -= 0.001
    t = np.zeros((3, 48))
    t[0, 0] = 0.5
    t[0, 1] = 1.0  # Fully dry previous step: source takes zero despite this demand.
    t[2, 0] = -0.5  # Year reset of roots cannot change already carried us.
    result = b.reconstruct(
        np.arange(1.0, 12.0), np.full(11, 0.10), initial_us, restart, reset, mc, profile, roots, annual, t
    )
    np.testing.assert_allclose(result.roots, roots, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(result.us, us, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(result.h, h, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(result.growth, g, atol=1e-15, rtol=0.0)
    np.testing.assert_array_equal(result.roots > 0, roots > 0)
    # An independent flatten/lag of source us exercises the real JAX uptake rule.
    past = np.vstack((initial_us, us.reshape(-1, 11)[:-1]))
    expected_u = np.asarray(jax.jit(jax.vmap(flux_replay.uptake))(past, t.ravel())).reshape(t.shape + (11,))
    np.testing.assert_allclose(result.u, expected_u, atol=1e-15, rtol=0.0)
    np.testing.assert_array_equal(result.gate, past.sum(-1).reshape(t.shape) > 1e-8)
    assert result.us[2, 0, 1] > 0.0 and result.u[2, 0, 1] == 0.0
    assert result.u[2, 0, 2] == -0.5 and result.u[0, 0, 2] == 0.5
    np.testing.assert_array_equal(result.u[0, 1], 0.0)
    np.testing.assert_allclose(b.faces_to_q(result.n, result.f), result.q, atol=1e-15, rtol=0.0)


def test_strict_uptake_gate_at_exact_and_adjacent_float_values():
    roots = np.array([0.0, 1.0] + [0.0] * 9)
    profile = np.full((1, 48, 11), 0.4)
    mc = np.full((1, 48, 11), 0.25)
    t = np.zeros((1, 48))
    t[0, 0] = -0.25
    first = np.array([0.0, 1e-8] + [0.0] * 9)
    args = (roots, roots, mc, profile, roots[None], np.array([True]), t)
    exact = b.reconstruct(np.ones(11), mc[0, 0], first, *args)
    assert not exact.gate[0, 0]
    np.testing.assert_array_equal(exact.u[0, 0], 0.0)
    first[1] = np.nextafter(1e-8, np.inf)
    above = b.reconstruct(np.ones(11), mc[0, 0], first, *args)
    assert above.gate[0, 0] and above.u[0, 0, 1] == -0.25


def test_independent_daily_net_balance_not_the_coordinate_identity():
    roots = np.array([0.0, 1.0] + [0.0] * 9)
    us = roots * 0.5
    thickness = np.full(11, 8.0)
    start = np.full(11, 0.25)
    mc = np.tile(start, (2, 48, 1))
    mc[0, :, 1] += 0.03125  # +.25 mm water, plus .25 mm root uptake.
    mc[1, :, 1] += 0.015625  # -.125 mm water, plus -.125 mm signed uptake.
    profile = np.full_like(mc, 0.4)
    annual = np.array([True, False])
    t = np.zeros((2, 48))
    t[:, 0] = [0.25, -0.125]
    daily_roots = np.tile(roots, (2, 1))
    actual = b.reconstruct(thickness, start, us, roots, roots, mc, profile, daily_roots, annual, t)
    source = dict(
        roots=daily_roots,
        us=np.tile(us, (2, 1)),
        humrel=np.full((2, 48), 0.5),
        next_humrel=np.full(2, 0.5),
        growth=np.full((2, 48), 0.4),
        transpir=t,
        clock=np.array([48, 96]),
    )
    ledger = np.zeros((2, len(water.FIELDS)))
    fields = water.fields_of(ledger)
    fields["bare"][:] = 0.25
    fields["runoff"][:] = [0.25, 0.0]
    rain = np.array([1.0, 0.0])
    checks, residual = b.compare(actual, thickness, start, us, mc, source, ledger, rain, annual)
    np.testing.assert_allclose(residual, 0.0, atol=1e-15, rtol=0.0)
    assert checks["passed"]
    fields["runoff"][0] += 0.125  # Deliberately inconsistent independent flux.
    checks, residual = b.compare(actual, thickness, start, us, mc, source, ledger, rain, annual)
    np.testing.assert_allclose(residual, [0.125, 0.0], atol=1e-15, rtol=0.0)
    assert not checks["passed"] and checks["daily_n_over"] == 1 and checks["q_inverse"] == 0.0


def test_window_aggregation_retains_matched_deltas_and_counts(monkeypatch):
    monkeypatch.setattr(b, "WINDOWS", dict(early=slice(None, 1), late=slice(1, None)))
    first = np.array([[[1.0, -2.0], [2.0, 3.0]], [[0.0, 1.0], [5.0, 0.0]]])
    second = first + np.array([[[1.0, 0.0], [-1.0, -1.0]], [[0.0, 0.0], [0.0, 0.0]]])
    rows = b.window_rows("site1", "vc110", {"Q": second}, group="delta", baseline={"Q": first})
    assert rows[0]["n"] == 2 and rows[0]["abs_sum"] == 2 and rows[0]["signed_sum"] == 0
    assert rows[0]["minimum"] == -1 and rows[0]["maximum"] == 1
    assert rows[1]["above_atol"] == 1 and rows[-1]["above_atol"] == 0
    other = b.window_rows("site2", "vc110", {"Q": first}, group="delta", baseline={"Q": second})
    aggregate = [b.derived(x) for x in b.aggregate(rows + other)]
    assert aggregate[0]["n"] == 4 and aggregate[0]["signed_mean"] == 0 and aggregate[0]["abs_mean"] == 1
    assert aggregate[1]["signed_mean"] == 0 and aggregate[1]["effective_fraction"] == 0.5


def test_shared_array_receipt_and_readonly(tmp_path):
    path = tmp_path / "shared.npy"
    original = np.zeros((2, 3))
    np.save(path, original)
    proof = dict(file=path.name, shape=[2, 3], dtype="float64", bytes=path.stat().st_size, sha=compact_audit.sha(path))
    value = b.open_array(path, proof, (2, 3), authenticate=True)
    try:
        assert not value.flags.writeable
        np.testing.assert_array_equal(value, original)
    finally:
        b.soil.close_mapping(value)
    np.save(path, np.ones((2, 3)))
    with pytest.raises(ValueError, match="fingerprint"):
        b.open_array(path, proof, (2, 3), authenticate=True)
