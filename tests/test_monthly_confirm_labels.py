import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import confirm_inputs, confirm_protocol
from research.monthly_coarse_graining import confirm_labels as module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")
    return module.file_sha(path)


def plan16():
    sites = [f"s{i:02}" for i in range(16)]
    arms = {
        "base": [1.0, 1.0, 1.0, 1.0],
        "mix1": [1.1, 1.0, 1.0, 1.0],
        "mix2": [1.0, 1.1, 1.0, 1.0],
        "mix3": [1.0, 1.0, 1.1, 1.0],
        "mix4": [1.0, 1.0, 1.0, 1.1],
    }
    return dict(
        physics="physics",
        groups={"confirm": sites},
        sites=[dict(site=s, group="confirm") for s in sites],
        trials={s: {"multipliers": arms} for s in sites},
    )


def test_complete_input_receipt_and_order(tmp_path, monkeypatch):
    plan = plan16()
    monkeypatch.setattr(confirm_protocol, "read", lambda p: (plan, "selection"))
    monkeypatch.setattr(confirm_inputs, "SOURCES", ("inputs",))
    monkeypatch.setattr(
        confirm_inputs,
        "checked_case",
        lambda p, row, selection, start: (
            {"site": row["site"], "status": "failed"},
            "sha-" + row["site"],
        ),
    )
    monkeypatch.setattr(module, "scripts", lambda names: {"inputs": "fixed"})
    monkeypatch.setattr(module.panel, "admission", lambda p, s, g, h: ({"site": s, "status": "failed"}, "sha-" + s))
    forcing = save(tmp_path / "receipts/forcing.json", {})
    start = save(
        tmp_path / "inputs-start.json",
        {"selection": "selection", "physics": "physics", "source": {"inputs": "fixed"}, "forcing": forcing},
    )
    inventory = dict(
        selection="selection",
        receipts={s: "sha-" + s for s in plan["groups"]["confirm"]},
        complete=True,
        source={"inputs": "fixed"},
        startup=start,
        forcing=forcing,
        control=None,
        records={s: {"digest": "sha-" + s, "status": "failed"} for s in plan["groups"]["confirm"]},
    )
    digest = save(tmp_path / "inputs.json", inventory)
    save(tmp_path / "inputs-complete.json", {"run": digest})
    result = module.contract(tmp_path)
    assert result[1:3] == ("selection", digest) and len(result[3]) == 16
    inventory["receipts"]["s02"] = "changed"
    digest = save(tmp_path / "inputs.json", inventory)
    save(tmp_path / "inputs-complete.json", {"run": digest})
    with pytest.raises(ValueError, match="input terminal receipt"):
        module.contract(tmp_path)


def test_multiplier_contract_rejects_bad_base_and_order():
    plan = plan16()
    plan["trials"]["s00"]["multipliers"]["base"][0] = 0.9
    with pytest.raises(Exception):
        module.multipliers(plan, "s00")
    plan = plan16()
    arms = plan["trials"]["s00"]["multipliers"]
    plan["trials"]["s00"]["multipliers"] = dict(reversed(list(arms.items())))
    with pytest.raises(Exception):
        module.multipliers(plan, "s00")


def fixture_roster(tmp_path, monkeypatch, partial=False):
    plan = plan16()
    source = {"source": "current"}
    monkeypatch.setattr(module, "scripts", lambda names: source)
    cases = {
        site: (dict(site=site, status="failed", reason="input unavailable"), "receipt-" + site)
        for site in plan["groups"]["confirm"]
    }
    case = dict(
        site="s00",
        status="admitted",
        case_sha256="case",
        initial_sha256="initial",
        weather_sha256="weather",
        atmosphere_sha256="forcing",
        checks={"parameters": [2.0, 3.0, 0.4, 5.0]},
    )
    cases["s00"] = case, "receipt-s00"
    save(tmp_path / "cases/s00/case.json", {"bundle": {"site_code": "s00", "panel_selection": "selection"}})
    monkeypatch.setattr(module, "contract", lambda p: (plan, "selection", "inputs", cases))
    arms = plan["trials"]["s00"]["multipliers"]
    names = module.NAMES[:2] if partial else module.NAMES
    meta = dict(
        format=1,
        days=2190,
        origin=dict(
            case="case",
            mode="control",
            initial="initial",
            weather="weather",
            forcing="forcing",
            bundle={"site_code": "s00", "panel_selection": "selection"},
        ),
        source=source,
        script=source,
        caller=source,
        confirmation_source=source,
        panel=dict(selection="selection", group="confirm", admission="receipt-s00", arms=list(module.NAMES)),
        multipliers=arms,
        arms={
            n: {
                "sha": "hash-" + n,
                "multipliers": arms[n],
                "parameters": (np.asarray(case["checks"]["parameters"]) * arms[n]).tolist(),
            }
            for n in names
        },
    )
    control = {"report": save(tmp_path / "labels/s00/control/run.json", {}), "max_abs": {"obs": 0.0}}
    meta["arms"]["base"]["readout_control"] = control
    run_sha = save(tmp_path / "labels/s00/run.json", meta)
    rows = {
        s: dict(site=s, case_receipt="receipt-" + s, status="failed", reason="input unavailable", arms={})
        for s in plan["groups"]["confirm"]
    }
    rows["s00"] = dict(
        site="s00",
        case_receipt="receipt-s00",
        case="case",
        status="failed" if partial else "admitted",
        reason="runtime failure" if partial else "",
        run=run_sha,
        days=2190,
        arms={n: "hash-" + n for n in names},
        control=control,
    )
    inv = dict(selection="selection", inputs="inputs", source=source, sites=rows, control_site="s00")
    inv_sha = save(tmp_path / "labels.json", inv)
    save(tmp_path / "labels-complete.json", {"run": inv_sha})
    return inv, meta


@pytest.mark.parametrize("partial", [False, True])
def test_roster_preserves_failed_and_partial_without_opening_npz(tmp_path, monkeypatch, partial):
    expected, _ = fixture_roster(tmp_path, monkeypatch, partial)
    result, digest = module.roster(tmp_path)
    assert result == expected and digest == module.file_sha(tmp_path / "labels.json")
    assert len(result["sites"]) == 16
    assert len(result["sites"]["s00"]["arms"]) == (2 if partial else 5)


def test_roster_rejects_changed_identity_and_unsealed_inventory(tmp_path, monkeypatch):
    inv, meta = fixture_roster(tmp_path, monkeypatch)
    meta["arms"]["mix1"]["parameters"][0] += 1
    inv["sites"]["s00"]["run"] = save(tmp_path / "labels/s00/run.json", meta)
    digest = save(tmp_path / "labels.json", inv)
    save(tmp_path / "labels-complete.json", {"run": digest})
    with pytest.raises(AssertionError):
        module.roster(tmp_path)
    save(tmp_path / "labels-complete.json", {"run": "wrong"})
    with pytest.raises(Exception):
        module.roster(tmp_path)


def test_run_retains_all_failed_inputs_and_recovers_inventory_seal(tmp_path, monkeypatch):
    plan = plan16()
    cases = {
        s: ({"site": s, "status": "failed", "reason": "input failure"}, "sha-" + s) for s in plan["groups"]["confirm"]
    }
    monkeypatch.setattr(module, "contract", lambda p: (plan, "selection", "inputs", cases))
    monkeypatch.setattr(module, "scripts", lambda names: {"source": "fixed"})
    monkeypatch.setattr(module, "runtime", lambda args: (object(), {}))
    monkeypatch.setattr(module, "watchdog", lambda proc: SimpleNamespace(set=lambda: None))
    monkeypatch.setattr(module, "verify_checkout", lambda args, plan: None)
    for key in ("PJRT_NPROC", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(key, "1")
    args = SimpleNamespace(cpu=10, panel=tmp_path, root=tmp_path, cache=tmp_path)
    module.run(args)
    result, _ = module.roster(tmp_path)
    assert len(result["sites"]) == 16
    assert all(r["status"] == "failed" and r["reason"] == "input failure" for r in result["sites"].values())
    (tmp_path / "labels-complete.json").unlink()
    module.run(args)
    assert module.roster(tmp_path)[0] == result


def test_control_invokes_independent_public_physics_once(tmp_path, monkeypatch):
    calls = []

    def fake_run(args):
        calls.append(args)
        save(args.output / "run.json", {"completed": True})

    monkeypatch.setattr(module.compact_run, "run", fake_run)
    args = SimpleNamespace(root=tmp_path, cache=tmp_path, cpu=10)
    case = {"case": str(tmp_path / "case")}
    control = module.ordinary_control(args, case, tmp_path)
    assert control == tmp_path / "control"
    assert calls[0].days == 2190 and calls[0].scale == [1.0] * 4 and calls[0].learned is False
    module.ordinary_control(args, case, tmp_path)
    assert len(calls) == 1


def test_roster_requires_control_on_first_completed_base(tmp_path, monkeypatch):
    inv, meta = fixture_roster(tmp_path, monkeypatch)
    del meta["arms"]["base"]["readout_control"]
    del inv["sites"]["s00"]["control"]
    inv["control_site"] = None
    inv["sites"]["s00"]["run"] = save(tmp_path / "labels/s00/run.json", meta)
    digest = save(tmp_path / "labels.json", inv)
    save(tmp_path / "labels-complete.json", {"run": digest})
    with pytest.raises(Exception):
        module.roster(tmp_path)
