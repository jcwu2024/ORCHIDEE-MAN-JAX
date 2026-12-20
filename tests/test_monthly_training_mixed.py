import numpy as np
import pytest

from research.monthly_coarse_graining import training_mixed as mixed


def test_length_does_not_reweight_sites(monkeypatch):
    monkeypatch.setattr(mixed.core, "objective", lambda p, n, x, block: (p * x.mean(), None))
    assert mixed.pair_loss(1.0, None, (np.zeros(6),), (np.ones(24),)) == 0.5


def test_update_invoked_once_after_both_successes(monkeypatch):
    calls = []

    def run(kernel, p, n, x):
        calls.append(kernel)
        if x < 0:
            raise ValueError("site rejected")
        return x, None

    def update(p, m, grads):
        calls.append("update")
        return sum(grads) / len(grads)

    monkeypatch.setattr(mixed, "execute", run)

    def evaluate(x, y):
        return mixed.apply_pair((3, 5), None, update, ("short", "long"), ((x,), (y,)))

    assert evaluate(3, 9) == 6
    assert calls == ["short", "long", "update"]
    for pair, expected in [((1, -1), ["short", "long"]), ((-1, 2), ["short"])]:
        calls.clear()
        with pytest.raises(ValueError, match="site rejected"):
            evaluate(*pair)
        assert calls == expected


def test_only_sample_fields_are_sliced():
    arr = np.arange(12).reshape(2, 6)
    row = mixed.row_view(
        {k: arr for k in ["terminal_1", "gradient", "obs", "loss", "stats", "parts", "average", "candidate", "adam_5"]},
        1,
    )
    assert set(row) == {"loss", "gradient", "terminal_1", "stats", "parts", "obs"}
    assert all(np.array_equal(v, arr[1:]) for v in row.values())
