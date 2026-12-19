import jax
import numpy as np
import pytest
from test_monthly_compact_carbon import sample

from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining import daily_reduced as model
from research.monthly_coarse_graining import daily_run as run


def test_numeric_resume_keeps_all_memory_and_rejects_a_lost_clock(tmp_path):
    with jax.enable_x64():
        plant = sample()[0]
        state = model.State(plant, np.arange(7.0), np.asarray(0.2), np.asarray(0.016), np.asarray(0.7), np.asarray(96))
        fields = package.flatten(dict(column=state))
        digest = package.save_npz(tmp_path / "final.npz", fields)
        old = state._replace(memory=np.zeros(7), clock=np.asarray(0))
        recovered = run.restore(old, tmp_path, digest)
        jax.tree.map(np.testing.assert_array_equal, state, recovered)
        bad = tmp_path / "bad"
        bad.mkdir()
        del fields["column.clock"]
        digest = package.save_npz(bad / "final.npz", fields)
        with pytest.raises(ValueError, match="state fields"):
            run.restore(old, bad, digest)


def test_daily_audit_rejects_nonconservation_even_if_carbon_valid():
    with jax.enable_x64():
        plant = sample()[0]
        live = float(np.sum(plant.carbon[:12]))
        init = model.State(plant, np.arange(7.0), np.asarray(0.2), np.asarray(0.016), np.asarray(0.7), np.asarray(0))
        end = init._replace(clock=np.asarray(96))
        obs = np.array([[2.0, 1.0, 10.0, 2.0, 0.6, 0.4], [0.0, -1.0, 9.0, 1.0, 1.0, 0.0]])
        fields = dict(
            obs=obs,
            clock=np.asarray([48, 96]),
            min_q=np.array([0.01, 0.02]),
            min_soil=np.full(2, 291.0),
            active=np.array([20, 0]),
        )
        for i, k in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
            fields["carbon." + k] = obs[:, i].copy()
        fields.update(
            {
                "carbon.valid": np.ones(2, dtype=bool),
                "carbon.live_carbon": np.array([live + 1, live]),
                "carbon.death": np.zeros(2),
                "carbon.turnover": np.zeros(2),
            }
        )
        assert run.audit(fields, init, end)["zero_days"] == 1
        fields["carbon.death"][0] = 1.0e-6
        with pytest.raises(ValueError, match="carbon closure"):
            run.audit(fields, init, end)
        fields["carbon.death"][0] = 0.0
        fields["obs"][0, 0] += 1.0
        with pytest.raises(AssertionError):
            run.audit(fields, init, end)
