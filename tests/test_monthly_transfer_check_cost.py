import numpy as np
import pytest

from research.monthly_coarse_graining import transfer_check_cost as cost


def test_comparison_uses_only_the_first_three_years_but_checks_exact_zeros():
    a = np.ones((2190, 6))
    a[1095:] *= 2
    b = np.ones((1095, 6))
    b[0, 1] += 1e-9
    assert cost.check_prefix(b, a)["max_abs"][1] < 1.1e-9
    a[0, 0], b[0, 0] = 0, 1e-13
    with pytest.raises(AssertionError):
        cost.check_prefix(b, a)
    with pytest.raises(ValueError):
        cost.check_prefix(b, a[:-1])


def test_ledger_keeps_six_year_scoring_and_optimizer_disjoint():
    def times(value):
        return dict(cpu_s=value, wall_s=2 * value)

    def candidate():
        return dict(
            original=dict(optimizer=times(3), evaluation=times(2), six_year_candidate_replay=times(14)),
            sample=times(7),
            decision_cost=times(0.5),
        )

    sites = {
        s: dict(
            base=dict(sample=times(5)),
            candidates={k: {tag: candidate() for tag in cost.TAGS} for k in cost.check.METHODS},
        )
        for s in cost.SITES
    }
    totals = cost.costs(sites)
    for row in totals.values():
        assert row["proposal_plus_check_baseline_in_hand"] == times(84)
        assert row["proposal_plus_check_share_by_site"] == times(94)
        assert row["proposal_plus_check_charge_per_target"] == times(124)
        assert row["separate_six_year_candidate_replay"] == times(112)
    del sites[cost.SITES[-1]]["candidates"]["metric"][cost.TAGS[1]]
    with pytest.raises(ValueError, match="timing targets"):
        cost.costs(sites)
