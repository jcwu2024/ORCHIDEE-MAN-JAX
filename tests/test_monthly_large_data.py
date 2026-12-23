"""Time/space admission, training IO and station weighting without real observations."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import large_data as data

BASE = "021.0-111.0"
EXTRA = "101.0-097.0"
SHORT = "253.0-105.0"


def record(site):
    return dict(
        site=site,
        fit_last=data.data.horizon(site),
        base="a" * 64,
        extra="b" * 64 if site != BASE else None,
        inputs="c" * 64,
        failure=None,
    )


def test_training_selection_is_bound_to_the_admitted_arm_set():
    examples = list(map(record, (BASE, EXTRA, SHORT)))
    roster = data.accepted(examples)
    assert tuple(roster) == (BASE, EXTRA, SHORT)
    assert [len(data.arms(r)) for r in roster.values()] == [5, 9, 9]
    assert roster[SHORT]["last"] == 1966
    for edited in (
        dict(record(SHORT), fit_last=1995),
        dict(record(BASE), extra="b" * 64),
        dict(record(EXTRA), extra=None),
        dict(record(BASE), inputs=None),
    ):
        with pytest.raises(ValueError):
            data.accepted([edited])
    with pytest.raises(ValueError):
        data.group_of("mixed_lo")
    missing = dict(record(BASE), base=None, failure={"stage": "input"})
    partial = dict(record(EXTRA), extra=None, failure={"stage": "extra"})
    kept = data.accepted([missing, partial])
    assert tuple(kept) == (EXTRA,) and data.arms(kept[EXTRA]) == data.bulk.BASE


def synthetic(days, value):
    target = SimpleNamespace(qsurf=np.full((days, 48), value + 2.0), stempdiag=np.full((days, 48, 11), value))
    return SimpleNamespace(weather=np.full((days, 48, 13), value), qair=np.full((days, 48), 2.0), target=target)


def test_station_weights_do_not_favor_longer_records_or_extra_arms():
    stats = None
    for days, arms, value in ((2, 5, 1.0), (7, 9, 5.0)):
        for _ in range(arms):
            stats = data.merge(stats, data.moments(synthetic(days, value), 1 / arms))
    norm = data.normalizer(stats)
    for field, floor in zip(norm, data.FLOORS, strict=True):
        np.testing.assert_allclose(field.offset, 3.0, atol=1e-14)
        np.testing.assert_allclose(field.divisor, np.maximum(floor, 2.0))
    encoded = data.encode(norm)
    assert data.encode(data.restore(encoded)) == encoded
    with pytest.raises(ValueError):
        data.restore({**encoded, "humidity.divisor": 0.0})
    with pytest.raises(ValueError):
        data.moments(synthetic(2, 1.0), -1.0)


def test_subset_hashes_entire_label_block_including_unused_arrays(tmp_path):
    file = tmp_path / "labels.npz"
    fields = {k: np.arange(3, dtype=float) for k in data.FIELDS}
    fields.update({f"unused{i}": np.ones(3) for i in range(54 - len(fields))})
    digest = data.store.saved(file, fields)
    assert tuple(data.subset(file, digest, 3)) == data.FIELDS
    with pytest.raises(ValueError):
        data.subset(file, digest, 4)
    fields["unused1"][-1] = 99
    np.savez(file, **fields)
    with pytest.raises(ValueError):
        data.subset(file, digest, 3)


def test_example_checks_horizon_before_reading():
    window = SimpleNamespace(index={"blocks": {"base": {}}}, last=1995, key=SHORT)
    with pytest.raises(ValueError, match="undeclared"):
        data.example(window, "base")
    window.last = 1966
    with pytest.raises(ValueError, match="undeclared"):
        data.example(window, "mixed_hi")
