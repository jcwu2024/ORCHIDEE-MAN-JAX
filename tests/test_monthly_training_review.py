import json

import pytest

from research.monthly_coarse_graining import training_review as review


def receipt():
    return dict(
        oracle=False,
        invalid=False,
        years=6,
        batch=1,
        max_live=1e-12,
        size=dict(rows=1, per_gradient=34512, daily=[1, 2190, 6], fields=77),
        parity=dict(
            reference="legacy",
            binding="known",
            passed=True,
            exact=dict(flux_sign=True, counts=True),
            errors=dict.fromkeys(review.ERRORS, 1e-14),
        ),
    )


def test_comparison_is_rechecked_not_trusted():
    r = receipt()
    review.comparison(r, "legacy", "known")
    for key, value in (("gradient", 1.0001e-8), ("stats", float("nan")), ("candidate", -1)):
        r = receipt()
        r["parity"]["errors"][key] = value
        with pytest.raises(ValueError, match="numerical"):
            review.comparison(r, "legacy", "known")
    for bad in ("counts", "flux_sign"):
        r = receipt()
        r["parity"]["exact"][bad] = False
        with pytest.raises(ValueError, match="discrete"):
            review.comparison(r, "legacy", "known")
    with pytest.raises(ValueError, match="reference"):
        review.comparison(receipt(), "legacy", "substitute")


def test_negative_controls_count_only_when_injected():
    r = receipt()
    r["invalid"] = True
    with pytest.raises(ValueError, match="negative"):
        review.comparison(r, "legacy", "known")
    r["rejected"] = {k: k + " failed" for k in review.CHECKS}
    review.comparison(r, "legacy", "known")
    r["invalid"] = False
    with pytest.raises(ValueError, match="negative"):
        review.comparison(r, "legacy", "known")


def test_boundaries():
    r = receipt()
    r["max_live"] = 1e-8
    with pytest.raises(ValueError, match="carbon"):
        review.comparison(r, "legacy", "known")
    r = receipt()
    r["size"]["per_gradient"] -= 1
    with pytest.raises(ValueError, match="shape"):
        review.comparison(r, "legacy", "known")


def test_recompute_median_and_keep_outlier():
    warm = [dict(wall_s=k, cpu_s=0.25) for k in [2, 31, 1]]
    tab = dict(warm=warm, first=dict(wall_s=55, cpu_s=0.5), stats=review.bench.describe(warm, 6, 2))
    result = review.timing(tab, 6, 2, 3)
    assert result["wall_s"] == dict(median=2, minimum=1, maximum=31)
    assert result["simulated_years_s"] == 6
    tab["stats"]["wall_s"]["maximum"] = 2
    with pytest.raises(ValueError, match="timing"):
        review.timing(tab, 6, 2, 3)


def test_reference_checks_live_source_and_control(tmp_path):
    d = tmp_path / "y6-b1"
    d.mkdir()
    r = receipt()
    r.update(
        oracle=True, mode="legacy", platform="cpu", status="passed", block=0, cpus=[10], inputs={}, source={"x": "A"}
    )
    meta = dict(source=r["source"], binding=dict(years=6, batch=1, inputs={}), control="legacy")
    (d / "control.json").write_text(json.dumps(meta))

    def check(src):
        return review.reference("y6-b1", {"legacy": (r, None)}, src, tmp_path, meta["binding"], False)

    assert check({"x": "A"})[0] == "legacy"
    with pytest.raises(ValueError, match="oracle source"):
        check({"x": "B"})
    r["mode"] = "serial"
    with pytest.raises(ValueError, match="eligibility"):
        check({"x": "A"})


def test_seal_and_publication_are_immutable(tmp_path):
    review.save_once(tmp_path / "run.json", b"{}")
    review.save_once(tmp_path / "complete.json", json.dumps({"run": review.sha(b"{}")}).encode())
    verify, _ = review.sealed(tmp_path)
    assert verify == {}
    with pytest.raises(ValueError, match="changed"):
        review.save_once(tmp_path / "run.json", b"{ }")
    (tmp_path / "run.json").write_bytes(b"{ }")
    with pytest.raises(ValueError, match="broken seal"):
        review.sealed(tmp_path)


def test_failed_runs_consume_cpu_but_are_never_comparisons():
    shared = dict(system="Windows", platform="cpu", cpu_total_s=2, wall_total_s=4)
    passed = dict(**shared, status="passed", oracle=True, negative_checks=2, max_live=1e-13)
    failed = dict(**shared, status="failed", run="oom")
    result = review.summary([failed, passed])["Windows-cpu"]
    assert result["attempted"] == 2 and result["total_process_cpu_s"] == 4
    assert result["passed"] == 1 and result["comparisons"] == 0 and result["max_diff"] is None
    assert result["failures"] == ["oom"] and result["rejected"] == 2


def test_device_peak_can_already_be_reached_during_build():
    snapshot = "index, name, memory.free [MiB]\n0, device-name, 1234 MiB"
    d = dict(peak_bytes_in_use=5 * 2**20, peak_pool_bytes=8 * 2**20, bytes_limit=10 * 2**20)
    r = dict(
        platform="gpu",
        device="device-name",
        mode="stream",
        mem=dict(compiled=dict(device=d), warm_step=dict(device=d)),
        environment={"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
        initial_gpu=snapshot,
        final_gpu=snapshot,
    )
    assert review.device_memory(r) == dict(
        device_build_peak_mib=5,
        device_peak_pool_mib=8,
        device_limit_mib=10,
        preallocate="false",
        initial_free_mib=1234,
        final_free_mib=1234,
    )
    r["device"] = "other"
    with pytest.raises(ValueError, match="device mismatch"):
        review.device_memory(r)
