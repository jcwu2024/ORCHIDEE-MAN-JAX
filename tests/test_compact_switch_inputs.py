"""No archive discovery, fitting or production inputs."""

import numpy as np
import pytest

from research.compact_physics.switches import baseline, inputs
from research.monthly_coarse_graining import compact_carbon, large_model, rooted_boundary


def restart():
    states = {f"state.{k}": np.arange(3, dtype=float) for k in large_model.State._fields if k != "plant"}
    states.update(
        {f"state.plant.{k}": np.arange(3, dtype=float) + 7 for k in compact_carbon.CompactCarbonState._fields}
    )
    states["state.clock"] = np.array([48, 96, 144])
    return states


def test_switch_allowlist_precedes_io(tmp_path):
    for site, n in zip(inputs.SITES, [5, 2], strict=True):
        row = inputs.select(inputs.experiment.HERE / "D7_FORWARD.tsv", site)
        assert int(row["usda"]) == n
    with pytest.raises(ValueError, match="outside"):
        inputs.select(tmp_path / "missing", "unselected")
    different = tmp_path / "roster.tsv"
    different.write_bytes(b"")
    with pytest.raises(ValueError, match="roster"):
        inputs.select(different, inputs.WARM)


def test_no_reset_or_foreign_memory():
    data = restart()
    old = inputs.restore(data, 2)
    assert old.clock == 96 and old.plant.vcmax == 8 and old.memory == 1
    for bad in (0, 4):
        with pytest.raises(ValueError, match="clock"):
            inputs.restore(data, bad)
    data["state.clock"][1] += 48
    with pytest.raises(ValueError, match="clock"):
        inputs.restore(data, 2)


def test_exact_wet_threshold_and_last_layer():
    # Slots 1 and 3 are all-dry from the point of view of current support.
    import jax.numpy as jnp

    weights = jnp.array([0.0, 0.5, 0.5] + [0.0] * 8)
    wet = jnp.full((4, 11), -1.0).at[:, 0].set(2.0).at[0, 1].set(0.0)
    wet = wet.at[1, 2].set(0.01).at[2, 1].set(1.0).at[3, 2].set(1.0)
    amount = jnp.full_like(wet, 0.4)
    last, h, g, gate, profile = rooted_boundary.uptake(weights, wet, amount)
    np.testing.assert_array_equal(np.asarray(gate) > 0, [0, 1, 0, 1])
    np.testing.assert_allclose(h, [0, 0.5, 0, 0.5])
    np.testing.assert_allclose(g, [0, 0.4, 0, 0.4])
    np.testing.assert_array_equal(last, np.eye(11)[2])
    assert profile[0, 1] == 0 and profile[2, 1] > 0
    roots, hs, gs = baseline.replay(weights[None], profile[None])
    np.testing.assert_array_equal(roots[0, 0], weights)
    np.testing.assert_array_equal(roots[0, 1], roots[0, 2])
    np.testing.assert_array_equal(h, hs[0])
    np.testing.assert_array_equal(g, gs[0])


def test_archive_roundtrip_is_immutable(tmp_path):
    record = {}
    arrays = dict(values=np.array([-0.0, 1.0]), mask=np.array([True, False]))
    inputs.write(tmp_path, record, "entry", arrays)
    assert len(record["files"]["entry"]) == 64
    with pytest.raises(FileExistsError):
        inputs.write(tmp_path, record, "entry", arrays)
    with pytest.raises(ValueError):
        inputs.write(tmp_path, record, "invalid", dict(values=np.array([np.nan])))
