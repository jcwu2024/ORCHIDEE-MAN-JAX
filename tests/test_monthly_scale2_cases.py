"""Exercise the fixed resource-only scope and the physical comparison gates."""

import numpy as np
import pytest

from research.monthly_coarse_graining import scale2_cases as cases


def arrays(n, *, labels=True):
    data = dict(
        clock=np.arange(n, dtype=np.int64),
        obs=np.ones((n, 6)),
        gpp=np.ones((n, 2)),
        humrel=np.ones((n, 2)),
        active=np.ones((n, 2), dtype=bool),
        roots=np.ones((n, 2)),
        us=np.ones((n, 2)),
    )
    count = cases.FIELDS if labels else cases.CONTROL_FIELDS
    data.update({f"field_{i}": np.ones(n) for i in range(count - len(data))})
    return data


def test_all_labels_and_exact_gate_parity():
    source = arrays(4)
    target = arrays(8)
    source["gpp"][0, 0] = 0.0
    target["gpp"][0, 0] = 1e-9
    source["humrel"][1, 0] = 1e-8
    target["humrel"][1, 0] = 1e-8 + 1e-9
    result = cases.compare_prefix(source, target, labels=True)
    assert result["field_count"] == cases.FIELDS and result["mismatch"] == 0
    assert not result["pass_all"]
    assert result["gates"]["fields"]["gpp_zero"]["mismatch"] == 1
    assert result["gates"]["fields"]["humrel_available"]["mismatch"] == 1
    target["gpp"][0, 0] = 0.0
    target["humrel"][1, 0] = 1e-8
    assert cases.compare_prefix(source, target, labels=True)["pass_all"]
    target["active"][0, 1] = False
    assert not cases.compare_prefix(source, target, labels=True)["pass_all"]


def test_physical_control_checks_all_fields_and_length():
    source = arrays(8, labels=False)
    target = arrays(8)
    assert cases.compare_prefix(source, target, labels=False)["pass_all"]
    target["clock"][7] = -1
    assert not cases.compare_prefix(source, target, labels=False)["pass_all"]
    del source["field_0"]
    with pytest.raises(ValueError, match="physical field count"):
        cases.compare_prefix(source, target, labels=False)


def test_benchmark_rejects_other_sites_before_opening_sources(tmp_path):
    with pytest.raises(ValueError, match="site outside"):
        cases.load_benchmark(tmp_path, tmp_path, "313.0-079.0", None)
    with pytest.raises(ValueError, match="site outside"):
        cases.physical_admission(tmp_path, "external")
    assert cases.SITES == ("021.0-111.0", "189.0-093.0")
    assert cases.DAYS == 48 * 365 and cases.CPU == 8


def test_manifest_retains_both_stations_and_source_hash(tmp_path):
    site = cases.SITES[0]
    d = tmp_path / "labels" / site
    cases.long_panel.save_json(d / "run.json", dict(status="ok", arms={"base": {"sha": "test"}}))
    index = cases.manifest(tmp_path)
    assert index["purpose"] == cases.PURPOSE and index["fixed_sites"] == list(cases.SITES)
    assert index["sites"][site]["entries"] == 1
    assert index["sites"][site]["receipt"] == cases.file_sha(d / "run.json")
    assert index["sites"][cases.SITES[1]] == {"status": "pending"}
    assert index["status"] == "pending-or-failed"
