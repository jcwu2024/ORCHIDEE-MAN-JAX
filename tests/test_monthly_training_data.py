"""Keep resource examples separate from any future supervised experiment."""

import numpy as np
import pytest

from research.monthly_coarse_graining import training_data as data


def test_resource_roster():
    assert data.roster(6, 8)[:2] == data.roster(48, 2) == ("021.0-111.0", "189.0-093.0")
    assert len(set(data.roster(6, 8))) == 8
    for invalid in ((48, 4), (24, 8), (6, 3), (0, 1), (25, 1)):
        with pytest.raises(ValueError):
            data.roster(*invalid)


def test_prefix_cuts_all_time_arrays_and_drops_extra_diagnostics():
    from research.monthly_coarse_graining.compact_driver import Days

    days = Days(None, None, np.arange(24) == 0, np.arange(24))
    item = (1, 2, 3, days, (np.ones((24, 48)), np.ones((24, 2))), None, None)
    s = data.prefix(item, 6)
    assert len(s) == 5 and s[:3] == item[:3]
    np.testing.assert_array_equal(s[3].end_clock, np.arange(6))
    assert s[4][0].shape == (6, 48) and s[4][1].shape == (6, 2)
    with pytest.raises(ValueError):
        data.prefix(item, 25)


def test_rejects_wrong_purpose_before_opening_any_data(tmp_path):
    (tmp_path / "run.json").write_bytes(b'{"purpose":"training"}')
    with pytest.raises(ValueError, match="input binding"):
        data.load(tmp_path, 48, 1)
