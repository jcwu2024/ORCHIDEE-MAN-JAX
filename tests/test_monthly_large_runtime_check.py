"""The independent run must consume exactly the two packages and preserve masks, values and gradients."""

import numpy as np
import pytest

from research.monthly_coarse_graining import large_runtime_check as check


def test_require_only_inference_inputs(tmp_path):
    a, b, c = check.layout(tmp_path, "P3-m48")
    paths = {folder / name for folder in (a, b) for name in ("manifest.json", "sha256.txt")}
    paths.update((a / "network.npz", b / "initial.npz", b / "forcing.npz"))
    check.check_opens(paths, a, b)
    with pytest.raises(ValueError):
        check.check_opens(paths | {c / "labels.npz"}, a, b)
    with pytest.raises(ValueError):
        check.check_opens(paths - {b / "forcing.npz"}, a, b)


def test_gradient_check_also_detects_small_zero_mask_changes():
    x = np.zeros((18250, 6))
    y = x.copy()
    g = np.zeros(5)
    assert check.compare_values(x, y, g, g)["passed"]
    assert not check.compare_values(x, y, g, g + 1.0e-3)["passed"]
    y[1000, 0] = 1.0e-13
    assert not check.compare_values(x, y, g, g)["passed"]
    with pytest.raises(ValueError):
        check.compare_values(x, y, g, [0.0, 0.0])
