"""B11d synthetic receipt, state and failure-slot checks; no real forecasts."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_conductance_transfer as transfer
from research.monthly_coarse_graining import bridge_conductance_transfer_summary as summary


def binding(seed=43, flags=("h", "dq")):
    root = transfer.ROOT
    old = transfer.original.CONTROL[seed]
    network = dict(seed=seed, width=24, memory=48)
    path = transfer.original.historical_path(root, "fit", seed)
    ck = dict(report=old["fit"], weights=old["weights"], step=1450, network=network)
    meta = dict(starting={"report": "pretrain"}, network=network)
    head = SimpleNamespace(supply=np.bool_("h" in flags), humidity=np.bool_("dq" in flags))
    gate = "a" * 64
    proof = dict(
        seed=seed,
        checkpoint=dict(**ck, folder=path.relative_to(root).as_posix(), start=meta["starting"]),
        head=dict(fit="b" * 64, evaluation="c" * 64, weights={"sha": "d" * 64}, parameters=19371),
        gate=dict(report=gate, selected=list(flags)),
        control={"43": "e" * 64, "71": "f" * 64},
    )
    return ck, meta, head, gate, proof


@pytest.mark.parametrize("flags", (("h",), ("dq",), ("h", "dq")))
def test_b11d_qualified_process_selection_binds_frozen_head(flags):
    ck, meta, head, gate, proof = binding(flags=flags)
    assert transfer.bind_guard(transfer.ROOT, 43, gate, ck, meta, head, proof) == list(flags)


def test_reject_wrong_guard_checkpoint_or_missing_control():
    ck, meta, head, gate, proof = binding()
    for field, change in (
        ("checkpoint", dict(proof["checkpoint"], weights="wrong")),
        ("head", dict(proof["head"], parameters=34512)),
        ("gate", dict(proof["gate"], selected=["dq"])),
        ("control", {"43": "e" * 64}),
    ):
        wrong = dict(proof, **{field: change})
        with pytest.raises(ValueError, match="guard"):
            transfer.bind_guard(transfer.ROOT, 43, gate, ck, meta, head, wrong)
    with pytest.raises(ValueError, match="guard"):
        transfer.bind_guard(transfer.ROOT, 43, "0" * 64, ck, meta, head, proof)
    with pytest.raises(ValueError, match="no eligible"):
        transfer.enabled_flags(SimpleNamespace(supply=False, humidity=False))


def test_terminal_memory_includes_both_complete_fast_histories():
    transfer.memory_field({"column.memory": np.zeros(104, dtype=np.float64)})
    for invalid in (np.zeros(48), np.zeros(104, dtype=np.float32), np.full(104, np.nan)):
        with pytest.raises(ValueError, match="memory"):
            transfer.memory_field({"column.memory": invalid})


def test_successful_terminal_slots_include_signed_recovery_only():
    failure = dict(status="failed", reason="negative")
    physical = dict(status="physical_failed", reason="original")
    success = dict(status="ok", final="digest")
    folder = Path("case")
    record = dict(
        kind="validation",
        sites={
            "ok": {"strict": {"arms": {"base": failure}}, "signed": {"arms": {"base": success}}},
            "229": {"strict": physical, "signed": physical},
        },
    )
    got = list(transfer.terminal_files(folder, record))
    assert got == [(folder / "ok/signed/base-end.npz", "digest")]
    record = dict(
        kind="long",
        sites={
            "249": {"backends": {"strict": failure, "signed": success}},
            "083": {"status": "physical_failed"},
        },
    )
    assert list(transfer.terminal_files(folder, record)) == [(folder / "249/signed/base-end.npz", "digest")]


def test_sealed_guard_proof_rejects_changed_memory_and_head_fields():
    ck, meta, head, gate, proof = binding()
    meta.update(
        contract=dict(seed=43, years={}),
        variant="m48",
        task="expanded",
        mode="extended",
        physics=transfer.long.long_panel.PHYSICS,
        roster={"group": "train"},
        parameters=transfer.BASE_PARAMETERS,
    )
    path = transfer.original.historical_path(transfer.ROOT, "fit", 43)
    inputs = (path, meta, set(), ck, None, None, head, proof, ["h", "dq"])
    ident, source = {"backend": "cpu"}, {"example": "hash"}
    record = dict(
        format=1,
        status="complete",
        kind="validation",
        group="validation",
        objective="joint",
        seed=43,
        variant="m48",
        task="expanded",
        mode="extended",
        runtime=ident,
        environment=transfer.ENV,
        source=source,
        protocol=transfer.batch.protocol_digest(),
        transfer_protocol=transfer.PROTOCOL,
        gate_sha=gate,
        guard=proof,
        enabled=["h", "dq"],
        fit=ck,
        network=meta["network"],
        parameters=34512,
        additional_parameters=19371,
        total_parameters=53883,
        packed_memory=104,
        training_roster=meta["roster"],
        training_windows={},
        physics=meta["physics"],
        obs=list(transfer.OBS),
        backend="cpu",
        precision="float64",
        fit_path=str(path),
    )
    complete = transfer.capacity.seal(record, "report")
    transfer.verify_receipt(record, "report", complete, inputs, ident, gate, source)
    for key, val in (("additional_parameters", 0), ("packed_memory", 48), ("enabled", ["h"]), ("objective", "signal")):
        with pytest.raises(ValueError, match="receipt"):
            transfer.verify_receipt(dict(record, **{key: val}), "report", complete, inputs, ident, gate, source)


def test_architecture_and_primary_gates_keep_historical_and_joint_distinct():
    ck, _, _, _, proof = binding(flags=("h",))
    rows = summary.architecture_rows(43, {"fit": ck}, {"fit": ck, "guard": proof, "enabled": ["h"]})
    assert rows[0]["objective"] == "historical" and rows[0]["total_parameters"] == 34512
    assert rows[1]["objective"] == "joint" and rows[1]["total_parameters"] == 53883
    assert rows[1]["supply_correction"] and not rows[1]["humidity_correction"]
    gates = [
        dict(objective="joint", reference="historical", seed=s, backend=b, full_eligible=True)
        for s in summary.SEEDS
        for b in summary.BACKENDS
    ]
    assert summary.eligibility(gates)["candidate_eligible"]
    gates[-1]["full_eligible"] = False
    result = summary.eligibility(gates)
    assert result["strict_both_seeds"] and not result["signed_both_seeds"] and not result["candidate_eligible"]
    with pytest.raises(ValueError, match="grid"):
        summary.eligibility(gates[:-1])
    wrong = copy.deepcopy(proof)
    wrong["head"]["parameters"] = 0
    with pytest.raises(ValueError):
        summary.architecture_rows(43, {"fit": ck}, {"fit": ck, "guard": wrong, "enabled": ["h"]})


def test_cli_requires_gate_and_only_development_or_long():
    root = transfer.ROOT
    assert transfer.forecast_path(root, "long", 71) == root / transfer.TRANSFER / "long/71"
    with pytest.raises(ValueError):
        transfer.forecast_path(root, "test", 43)
    args = [
        "--root",
        "root",
        "--output",
        "out",
        "--cache",
        "cache",
        "--cpu",
        "0",
        "--seed",
        "43",
        "--gate-sha",
        "a" * 64,
    ]
    assert transfer.options(args + ["--kind", "validation"]).kind == "validation"
    with pytest.raises(SystemExit):
        transfer.options(args + ["--kind", "confirmation"])
    with pytest.raises(SystemExit):
        transfer.options(args[:-2] + ["--kind", "long"])
