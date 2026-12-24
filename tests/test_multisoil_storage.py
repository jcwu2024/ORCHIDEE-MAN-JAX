import pytest

from research.monthly_coarse_graining.multisoil_storage import verified_keys


def test_pack_and_check_must_identify_the_same_bytes_and_destination():
    sizes = {"s/phase-01": 12}
    entries = {"s/phase-01": {"files": {"a": {"size": 7}, "b": {"size": 5}}}}
    a = dict(mode="pack", pin="p", stage_bytes=sizes, bytes=12, files=2, stages=list(sizes), target_batch="N/a")
    b = {**a, "mode": "verify"}
    assert verified_keys(entries, "p", a, b) == sizes
    for wrong in (
        {"pin": "q"},
        {"stage_bytes": {"s/phase-01": 14}},
        {"files": 1},
        {"target_batch": "N/b"},
        {"mode": "pack"},
    ):
        with pytest.raises(ValueError):
            verified_keys(entries, "p", a, {**b, **wrong})
