"""Guard checkpoint shapes and the labeled architecture carried by the standalone predictions."""

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import architecture_network as network
from research.monthly_coarse_graining import architecture_predict as pred
from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import daily_fit


@pytest.mark.parametrize("variant", network.VARIANTS)
def test_restore_variant_template(tmp_path, variant):
    with jax.enable_x64():

        def scale(n):
            return net.Scale(np.zeros(n), np.ones(n))

        conf = pred.config(variant)
        p = network.initialize(**conf)
        norm = net.Norm(scale(13), scale(()), scale(11))
        f = tmp_path / "fit.npz"
        digest = daily_fit.save(f, p, norm)
        got = pred.restore(f, digest, conf)
        jax.tree.map(np.testing.assert_array_equal, (p, norm), got)
        assert sum(v.size for v in jax.tree.leaves(p)) == pred.COUNTS[variant]
        with pytest.raises(ValueError):
            pred.restore(f, digest, pred.config("control" if variant == "attention" else "attention"))


def test_protocol_and_known_layout():
    assert pred.sha(pred.PLAN) == pred.PROTOCOL
    with pytest.raises(ValueError):
        pred.config("other")
    with pytest.raises(ValueError):
        pred.Predict(None, None, "control", "unknown", {})
