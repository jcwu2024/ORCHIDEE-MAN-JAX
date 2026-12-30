"""Array-only tests for the discrete logic. Actual primal and gradient run on test nodes."""

import numpy as np
import pytest

from research.monthly_coarse_graining.d15_prefix import support


def test_support():
    rng = np.random.default_rng(33)
    for j in range(120):
        entering = rng.random(11) > 0.45
        entering[0], entering[1] = False, True
        wet = rng.random((48, 11)) < (j % 11) * 0.1
        wet[:, 0] = False
        wet[10:17] = False
        # Equal first 47 bits, differing at the lowest bit.
        if j == 0:
            entering[2] = True
            wet[-1, 2] = True
        before = support(np, entering, wet)
        previous = entering.copy()
        for current, row in zip(before, wet, strict=True):
            np.testing.assert_array_equal(current, previous)
            previous = previous & row if (previous & row).any() else previous
        k = j % 48
        wet[k:] = ~wet[k:]
        np.testing.assert_array_equal(support(np, entering, wet)[: k + 1], before[: k + 1])
    with pytest.raises(ValueError):
        support(np, entering, wet[1:])
