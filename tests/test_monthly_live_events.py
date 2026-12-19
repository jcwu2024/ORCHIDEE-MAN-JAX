import numpy as np
import pytest

from research.monthly_coarse_graining.live_events import branch_events, layer_margins, root_events


def root_fixture():
    shape = (2, 48, 11)
    field = dict(
        roots=np.ones(shape),
        inlet_roots=np.ones(shape),
        uptake=np.ones(shape),
        istp=np.arange(718321, 718417).reshape(2, 48),
    )
    return field


def test_root_recovery_and_terminal_support_loss():
    ref, alt = root_fixture(), root_fixture()
    alt["roots"][0, 3, 2] = 0  # A brief loss at day 1, step 4, node 3.
    alt["roots"][1, 3:, 6] = 0  # Sustained from day 2, step 4, node 7.
    alt["inlet_roots"][1, 4:, 6] = 0
    alt["uptake"][alt["roots"] == 0] = 0
    r_margin = np.ones((2, 48, 11))
    a_margin = r_margin.copy()
    a_margin[0, 3, 2] = -0.25
    a_margin[1, 3, 6] = -0.5

    out = root_events(ref, alt, r_margin, a_margin)
    assert out["first"]["day"] == 1 and out["first"]["step"] == 4
    assert out["first"]["istp"] == 718324
    node = out["first"]["nodes"][0]
    assert node["node"] == 3 and node["alt"]["wilt_margin_mm"] == -0.25
    assert node["alt"]["zeroed_this_step"] and not node["alt"]["zero_with_positive_margin"]
    assert out["recovered_episodes"] == 1
    assert out["last_equal"]["day"] == 2 and out["last_equal"]["step"] == 3
    assert out["sustained_from"]["day"] == 2 and out["sustained_from"]["step"] == 4
    assert out["sustained_steps"] == 45
    assert out["last"]["nodes"][0]["alt"]["already_zero"]
    assert out["last"]["nodes"][0]["alt"]["zero_with_positive_margin"]
    assert out["by_node"]["7"]["alt_already_zero_with_positive_margin_steps"] == 44
    assert out["periods"]["full"]["steps"] == 46
    equal = root_events(ref, ref, r_margin, r_margin)
    assert equal["first"] is None and equal["sustained_from"] is None


def test_layer_integral_and_original_wilt_threshold():
    from jax_orchidee.sechiba import hydrol as hy

    shape = (1, 48, 11)
    dz = np.r_[0, np.full(10, 2.0)]
    mc = np.full(shape, float(hy.USDA_MCW[1]) + 0.01)
    mc[0, 0] = float(hy.USDA_MCW[1]) - 0.01
    f = dict(
        final_mc=mc,
        liquid=mc,
        dz=np.broadcast_to(dz, shape),
        frozen=np.zeros(shape),
        area=np.broadcast_to(np.eye(6)[3], (1, 48, 6)),
    )
    margin, wilt = layer_margins(f)
    np.testing.assert_allclose(margin[0, 0], -0.01 * np.r_[1, np.full(9, 2), 1], atol=1e-15)
    np.testing.assert_allclose(margin[0, 1], +0.01 * np.r_[1, np.full(9, 2), 1], atol=1e-15)
    np.testing.assert_allclose(wilt, hy.USDA_MCW[1] * np.r_[1, np.full(9, 2), 1])


def test_branch_partition_exact_zero_and_reconciliation():
    def row(day, gpp, maint, growth):
        return dict(day=day, GPP=gpp, resp_maint=maint, resp_growth=growth, NPP=gpp - maint - growth)

    ref = [row(1, 0, 1, 0), row(2, 2, 0.4, 0.2), row(3, 1, 0.2, 0.1)]
    alt = [row(1, 2, 0.4, 0.2), row(2, 0, 0.8, 0), row(3, 4, 0.5, 0.4)]
    report = branch_events(ref, alt)
    assert report["day1"]["new_positive"]["day_indices"] == [1]
    full = report["full"]
    assert full["new_positive"]["day_indices"] == [1]
    assert full["lost_positive"]["day_indices"] == [2]
    assert full["same_branch"]["day_indices"] == [3]
    assert full["total_gap"]["GPP"] == 3
    assert full["new_positive"]["gaps"]["NPP"] == pytest.approx(2.4)
    assert max(abs(v) for v in full["branch_sum_minus_total"].values()) < 1e-14
    assert full["alt_zero_days"] == full["ref_zero_days"] == 1
