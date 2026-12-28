"""Canonical teacher labels, including distinct end-of-day exits."""

import numpy as np
import pytest

from research.monthly_coarse_graining import forge_schema as teacher


def test_teacher_view_preserves_signed_values_and_requires_true_subdaily_fields():
    columns = teacher.schema()
    assert len(columns) == 15
    z = {k: np.zeros((3, *v["shape"][1:]), np.float64) for k, v in columns.items()}
    z["obs"][2, 0] = -0.0001
    z["next_humrel"][:] = [0.2, 0.3, 0.4]
    z["humrel"][:, 0] = [0.1, 0.2, 0.3]
    entering = dict(humrel=0.1, qsurf=0.0)
    assert teacher.validate_block(z, 3, entering) == dict(humrel=0.4, qsurf=0)
    assert z["obs"][2, 0] == -0.0001
    with pytest.raises(ValueError, match="invalid stempdiag"):
        teacher.validate_block(dict(z, stempdiag=z["stempdiag"][:, 0]), 3, entering)
    with pytest.raises(AssertionError, match="first inlet"):
        teacher.validate_block(z, 3, dict(entering, humrel=0.0))
    z["next_humrel"][1] = 0.2
    with pytest.raises(AssertionError, match="daily handoff"):
        teacher.validate_block(z, 3, entering)
