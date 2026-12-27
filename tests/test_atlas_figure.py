"""Figure source values must match the score's site-first, paired contrasts."""

import numpy as np
import pytest

from research.monthly_coarse_graining import atlas_figure as fig


def test_average_absolute_first_and_gains_from_1995():
    x = np.zeros((2, 50, 2))
    y = np.zeros((3, 2, 50, 2))
    y[0, 0, :, 0] = 4
    y[0, 1, :, 0] = -6
    y[1, 0, 34, :] = (6, -5)
    y[1, 0, 49, :] = (3, 1)
    y[2, 0, 49, :] = (-4, 2)
    y[2, 1, 34, :] = (5, -4)
    curve, gain, delta = fig.summarize(x, y)
    np.testing.assert_array_equal(curve[0, :, 0], 5)
    np.testing.assert_array_equal(gain[0], 0)
    np.testing.assert_array_equal(delta, [[1, -4], [5, 4]])
    np.testing.assert_array_equal(fig.summarize(x + 10, y + 10)[2], delta)


def test_require_complete_pair():
    x = np.zeros((1, 50, 2))
    with pytest.raises(ValueError, match="paired stock"):
        fig.summarize(x, [x, x])
    y = np.repeat(x[None], 3, axis=0)
    y[0, 0, 15, 0] = np.nan
    with pytest.raises(ValueError, match="paired stock"):
        fig.summarize(x, y)


def test_static_membership_and_shared_station_order():
    a, b = fig.plan.DEV[:2]
    names = ["D4", "D7C", "D9-005"]

    def row(scale):
        ref = np.zeros((50, 6))
        diff = np.zeros_like(ref)
        diff[49, :2] = scale
        return dict(
            soil=2,
            compact=dict(annual=ref.tolist()),
            models={
                n: dict(signed=dict(annual=(i * diff).tolist(), negative_days=0, wall=1.0)) for i, n in enumerate(names)
            },
        )

    rows = {a: row(2.0), b: row(3.0)}
    report = dict(models=[dict(name=k) for k in names], rows=rows, report={})
    report["report"]["compact"] = {"signed": fig.score.group(rows, names, "compact", "signed")[0]}
    sites, curves, delta = fig.arrays(report, "compact", "signed")
    assert set(sites) == {a, b}
    np.testing.assert_array_equal(curves[:, -1, 0], [0, 2.5, 5.0])
    np.testing.assert_array_equal(sorted(delta[:, 0]), [2.0, 3.0])
    report["report"]["compact"]["signed"]["common"].append(fig.plan.TRAIN[0])
    with pytest.raises(ValueError, match="development only"):
        fig.arrays(report, "compact", "signed")
