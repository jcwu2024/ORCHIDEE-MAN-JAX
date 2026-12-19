import json

import numpy as np
import pytest

from research.monthly_coarse_graining.panel_native import CLOCK, checked_year, select_slots, target_result


def test_fixed_slots_ignore_inverse_success():
    rows = [
        {"site": "excluded", "status": "excluded"},
        {"site": "first", "status": "admitted"},
        {"site": "second", "status": "admitted"},
        {"site": "third", "status": "admitted"},
    ]
    roster = {"group": "test", "rows": rows}
    slots = select_slots(roster)
    assert [(s["row"]["site"], s["tag"]) for s in slots] == [
        ("first", "mixed_lo-noise0"),
        ("second", "mixed_hi-noise0"),
    ]
    fitted = {"status": "ok", "physical_parameters": [1, 2, 3, 4]}
    record = {
        "sites": {
            "first": {"results": {slots[0]["tag"]: {"status": "failed", "reason": "solver"}}},
            "third": {"results": {slots[1]["tag"]: fitted}},
        }
    }
    assert target_result(record, slots[0]) == (None, "solver")
    assert target_result(record, slots[1]) == (None, "missing inverse experiment")
    assert select_slots(roster) == slots
    record["sites"]["second"] = {"results": {slots[1]["tag"]: fitted}}
    assert target_result(record, slots[1]) == (fitted, None)
    short = select_slots({"group": "test", "rows": rows[:2]})
    assert short[1]["row"] is None
    assert target_result(record, short[1]) == (None, "no admitted station for the fixed slot")
    with pytest.raises(ValueError, match="test roster"):
        select_slots({"group": "train", "rows": rows})


def test_deck_patch_preserves_arjv_and_non_target_entries():
    from research.monthly_coarse_graining.fast_deck import patch_deck
    from research.monthly_coarse_graining.native_return import PARAMS

    original = (
        "\r\n".join(f"{key}__00014 = 1.0 # preserve" for key in PARAMS)
        + "\r\nARJV__00014 = 0.71\r\nVCMAX25__00013 = 4.1\r\n"
    ).encode()
    values = [0.1, 0.25, 12.75, 1024.0]
    actual = patch_deck(original, dict(zip(PARAMS, values, strict=True)))
    lines = actual.decode().splitlines()
    assert [float(line.split("=")[1].split()[0]) for line in lines[:4]] == values
    assert all(line.endswith("# preserve") for line in lines[:4])
    assert lines[4:] == ["ARJV__00014 = 0.71", "VCMAX25__00013 = 4.1"]
    assert actual.count(b"\r\n") == original.count(b"\r\n")


def test_native_daily_comparison_retains_zero_gpp_mismatch_and_clock():
    from research.monthly_coarse_graining.native_return import compare_daily

    reference = np.zeros((366, 6))
    candidate = reference.copy()
    candidate[365, 0] = 1e-12
    result = compare_daily(reference, candidate, 1963, CLOCK)
    assert not result["pass_gate"]
    assert result["first_above_atol"] is None
    assert result["zero_gpp_mismatch"] == [{"day": 366, "year": 1964, "doy": 1, "clock": CLOCK + 366 * 48}]
    assert compare_daily(reference, reference, 1963, CLOCK)["pass_gate"]


def test_annual_receipt_verifies_hashes_chain_parameters_and_closure(tmp_path):
    from research.monthly_coarse_graining.compact_audit import AuditError, sha
    from research.monthly_coarse_graining.hybrid_run import FIELDS, audit
    from research.monthly_coarse_graining.native_return import PARAMS

    folder = tmp_path / "1964"
    folder.mkdir()
    restart = folder / "final.pkl"
    restart.write_bytes(b"synthetic restart bytes")
    deck = folder / "used_run.def"
    deck.write_bytes(b"synthetic deck")
    contract = {"params": [1, 2, 3, 4], "arjv": 0.7, "deck": sha(deck)}
    before = dict(zip(PARAMS, contract["params"], strict=True), ARJV=contract["arjv"])
    initial = CLOCK + 365 * 48
    ledger = folder / "days.jsonl"
    values = np.zeros((365, 10))
    ledger.write_text(
        "\n".join(
            json.dumps(dict(day=i, clock=initial + 48 * i, **dict(zip(FIELDS, row, strict=True))))
            for i, row in enumerate(values.tolist(), 1)
        )
        + "\n",
        encoding="utf8",
    )
    previous = {"restart_sha256": "previous-file", "last_state": "previous-state", "endpoint": {"biomass": 0.0}}
    receipt = dict(
        contract=contract,
        year=1964,
        days=365,
        initial_clock=initial,
        last_clock=initial + 365 * 48,
        previous_sha256=previous["restart_sha256"],
        start_state=previous["last_state"],
        last_state="new-state",
        restart_sha256=sha(restart),
        daily_sha256=sha(ledger),
        previous_carbon=0.0,
        before_first_day=before,
        after_first_day=before,
        later_parameters=before,
        **audit(values, 0.0),
    )
    report = folder / "year.json"
    report.write_text(json.dumps(receipt), encoding="utf8")
    actual, data = checked_year(folder, sha(report), contract, 1964, previous)
    assert actual == receipt
    np.testing.assert_array_equal(data, values)
    with pytest.raises(ValueError, match="restart chain"):
        checked_year(folder, sha(report), contract, 1964, dict(previous, last_state="different"))
    receipt["later_parameters"] = dict(before, ARJV=0.6)
    report.write_text(json.dumps(receipt), encoding="utf8")
    with pytest.raises(ValueError, match="effective ARJV"):
        checked_year(folder, sha(report), contract, 1964, previous)
    receipt["later_parameters"] = before
    report.write_text(json.dumps(receipt), encoding="utf8")
    restart.write_bytes(b"tampered restart bytes")
    with pytest.raises(AuditError, match="SHA-256 mismatch"):
        checked_year(folder, sha(report), contract, 1964, previous)
