import pytest

from research.monthly_coarse_graining import bridge_figure as fig


def tables():
    return fig.read("BRIDGE_EXCESS_B_PAIRS", fig.B7B), fig.read("BRIDGE_EXCESS_C_OVERVIEW", fig.B7C)


def test_full_sources_and_two_distinct_domains():
    rows = fig.humidity_rows(*tables())
    assert len(rows) == len(set(r[:5] for r in rows)) == 24
    for panel, entry, n, seed, metric, old, new, change in rows:
        assert seed in (43, 71)
        assert change == pytest.approx(100 * (new / old - 1))
        if panel == "a":
            assert n == 58 and entry == "signed"
        else:
            assert panel == "b" and entry == "strict"
            assert n == (7 if metric in ("A", "B", "D") else 8)
    assert all(r[-1] < -25 for r in rows if r[4] == "q_mae")
    assert all(r[-1] > 0 for r in rows if r[0] == "b" and r[4] == "D")


def test_changed_and_incomplete_sources_are_rejected():
    with pytest.raises(ValueError, match="changed"):
        fig.read("BRIDGE_EXCESS_C_OVERVIEW", "wrong")
    b, c = tables()
    row = fig.one(b, cohort="all58", seed=43, metric="D")
    with pytest.raises(ValueError, match="duplicate"):
        fig.humidity_rows(b + [row], c)
    row["n"] = "57"
    with pytest.raises(ValueError, match="coverage"):
        fig.humidity_rows(b, c)
    b, c = tables()
    fig.one(c, backend="strict", seed=71, objective="coupled")["long_n"] = "7"
    with pytest.raises(ValueError, match="coverage"):
        fig.humidity_rows(b, c)


@pytest.mark.parametrize(("a", "b"), [(0, 1), (1, -1), (float("nan"), 1), (1, float("inf"))])
def test_error_change_requires_finite_value_and_positive_reference(a, b):
    with pytest.raises(ValueError):
        fig.pair("a", "signed", 58, 43, "q_mae", a, b)
