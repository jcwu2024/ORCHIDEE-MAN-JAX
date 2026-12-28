"""Only census packets from the two scoped allocations, limited to physical train/dev."""

import pytest

from research.compact_physics.global_validation import restore


def test_new_packet_name_and_role_are_bound():
    row = {"isolation": "train", "reuse": None}
    assert restore.scope(row, "17769158-train-22") == ("17769158", "train")
    assert restore.scope(dict(row, isolation="dev"), "17767748-dev-01") == ("17767748", "dev")
    for name in (
        "../17769158-train-22",
        "17769158-train-22.tar",
        "17769158-dev-22",
        "17769158-train-22/",
        "123-train-01",
        "17769158-test-01",
    ):
        with pytest.raises(ValueError):
            restore.scope(row, name)
    with pytest.raises(ValueError):
        restore.scope(dict(row, isolation="test"), "17769158-test-01")
    with pytest.raises(ValueError):
        restore.scope(dict(row, reuse=True), "17769158-train-22")
