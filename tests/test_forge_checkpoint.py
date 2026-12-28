"""D10 coverage, clock and immutable optimizer checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import forge_checkpoint as ck
from research.monthly_coarse_graining import forge_method as method
from research.monthly_coarse_graining import forge_pool as pool
from research.monthly_coarse_graining import forge_steps as steps
from research.monthly_coarse_graining import forge_train as fit


def sample():
    config = dict(arm="m96", stage="J", order=pool.groups("J")[1])
    sites = config["order"][0]
    x = dict(begin=1, end=730, segments=2, attempted=True, updated=True, loss=[0.1] * 4)
    return dict(
        config=config,
        batch=1,
        sites=sites,
        initial=0,
        previous=None,
        step=1,
        updates=1,
        records=[x],
        wall_s=1.0,
        cpu_s=0.5,
        peak=dict(peak_mib=1),
        read_s=0.1,
    )


def test_no_silent_tail_or_failure():
    r = sample()
    assert ck.audit(r, r["sites"], "J", 1, 0) == 1
    stats = fit.summarize([r])
    assert stats["full_update"] == 4 and stats["station_days"] == 2920
    r["records"][0].update(updated=False, failure="rejected")
    with pytest.raises(ValueError, match="Adam"):
        ck.audit(r, r["sites"], "J", 1, 0)
    r.update(step=0, updates=0)
    assert ck.audit(r, r["sites"], "J", 1, 0) == 0
    stats = fit.summarize([r])
    assert stats["failed_batches"] == [1] and stats["full_update"] == 0 and stats["any_update"] == 0
    r["records"][0].update(begin=2)
    with pytest.raises(ValueError, match="window"):
        ck.audit(r, r["sites"], "J", 1, 0)


def test_atomically_resume_true_adam(tmp_path):
    row = sample()
    p = method.initialize("m96")
    o = steps.optimizer("J").init(p)
    g = jax.tree.map(jnp.ones_like, p)
    p, o, _, _ = steps.commit_update("J", p, o, g, 1)
    pin = ck.save(tmp_path, row, p, o)
    rows, last = ck.chain(tmp_path, row["config"])
    assert pin == last and len(rows) == 1
    p2, o2 = ck.restore(tmp_path, rows[0])
    expected = steps.commit_update("J", p, o, g, 1)
    actual = steps.commit_update("J", p2, o2, g, 1)
    jax.tree.map(np.testing.assert_array_equal, expected, actual)
    assert ck.adam_count(actual[1]) == 2
    with (ck.folder(tmp_path, 1) / "state.npz").open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="digest"):
        ck.chain(tmp_path, row["config"])
