"""Ordered worker dispatch and rejection of incomplete minibatches."""

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import training_parallel as parallel


class Local:
    def __init__(self, events, fail=False):
        self.events, self.fail = events, fail

    def compute(self, p, norm, key):
        self.events.append(("local", key))
        if self.fail:
            raise ValueError("bad local")
        return key, np.asarray(p)


class Remote:
    def __init__(self, events, fail=False):
        self.events, self.fail = events, fail

    def submit(self, _, p, norm, key):
        self.events.append(("submitted", key))
        self.key, self.p = key, np.asarray(p)

    def receive(self):
        self.events.append(("received", self.key))
        if self.fail:
            raise ValueError("bad remote")
        return self.key, self.p


def test_two_rows_dispatch_concurrently_but_return_in_original_order():
    events = []
    first, second = parallel.ordered_batch(Local(events), Remote(events), np.array(3), None, ("a", "b"))
    assert events == [("submitted", "b"), ("local", "a"), ("received", "b")]
    assert first[0] == "a" and second[0] == "b"


def test_a_singleton_never_enters_the_remote_queue():
    events = []
    rows = parallel.ordered_batch(Local(events), Remote(events), np.array(3), None, ("z",))
    assert len(rows) == 1 and events == [("local", "z")]


@pytest.mark.parametrize("local_fail,remote_fail", [(True, False), (False, True), (True, True)])
def test_failure_drains_the_remote_and_prevents_return(local_fail, remote_fail):
    events = []
    with pytest.raises(ValueError, match="bad"):
        parallel.ordered_batch(Local(events, local_fail), Remote(events, remote_fail), np.array(3), None, ("a", "b"))
    assert events == [("submitted", "b"), ("local", "a"), ("received", "b")]


def test_average_and_single_original_update():
    calls = []

    def update(p, adam, g):
        calls.append(np.asarray(g))
        return p - g, adam + 1, np.linalg.norm(g), np.linalg.norm(g)

    p = np.array([3.0, 7.0])
    with jax.enable_x64():
        result = parallel.apply_batch(
            p, np.array(0), (({"key": "a"}, np.array([2.0, 4.0])), ({"key": "b"}, np.array([4.0, 2.0]))), update
        )
        np.testing.assert_array_equal(result[0], [0.0, 4.0])
        assert len(calls) == 1 and result[1] == 1
        np.testing.assert_array_equal(calls[0], [3.0, 3.0])
        single = parallel.apply_batch(p, np.array(0), (({"key": "s"}, np.array([1.0, 2.0])),), update)
        np.testing.assert_array_equal(single[0], [2.0, 5.0])
