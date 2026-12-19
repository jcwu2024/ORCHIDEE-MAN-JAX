import csv
import json

import numpy as np
import pytest

from research.monthly_coarse_graining.coupled_horizon import validate
from research.monthly_coarse_graining.coupled_metrics import SCALARS
from research.monthly_coarse_graining.decoder_weather import weather
from research.monthly_coarse_graining.live_summary import MODES, PHASES, SEEDS, SITES, hash_file, run


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


def artificial(site, learned):
    _, _, start, days = SITES[site]
    shape = (days, 48)
    f = {k: np.zeros(shape) for k in SCALARS}
    f.update(istp=np.arange(start + 1, start + 1 + days * 48).reshape(shape))
    for k in ("roots", "inlet_roots", "inlet_us", "uptake", "sink"):
        f[k] = np.zeros((*shape, 11))
    for k in ("inlet_mc", "final_mc"):
        f[k] = np.full((*shape, 11), 0.25)
    f["dz"] = np.broadcast_to(np.r_[0.0, np.full(10, 2.0)], (*shape, 11))
    for k in ("store_in", "store", "ground", "rain", "under", "t2m", "pb", "qair", "v", "u", "lwdown", "precip_snow"):
        f[k] = np.zeros(shape)
    f["ptn"] = np.full((*shape, 4), 290.0)
    f["tmcint"] = np.full(shape, 5.0)
    f["weather"] = weather(f)
    if learned:
        day = 84 if site == "109" else 0
        f["gpp"][day, 0] = 2.0
        f["ptn"][day, 0] += 1.0
        f.update(
            proposal=np.zeros((*shape, 13)),
            feasible=np.ones(shape, dtype=bool),
            balance=np.zeros(shape),
            virtual_budget=np.zeros(shape),
            virtual_live=np.zeros(shape),
        )
    rows = []
    stock = 100.0
    for d in range(days):
        gpp = float(f["gpp"][d].sum())
        old, stock = stock, stock + gpp
        rows.append(
            dict(
                day=d + 1,
                clock=start + 48 * (d + 1),
                previous_carbon=old,
                biomass=stock,
                GPP=gpp,
                NPP=gpp,
                AGB=stock,
                BGB=stock,
                resp_maint=0.0,
                resp_growth=0.0,
                co2_to_bm=0.0,
                bm_to_litter=0.0,
                turnover_daily=0.0,
            )
        )
    return f, rows


def fixture(tmp_path):
    live = tmp_path / "live"
    live.mkdir()
    tables = {}
    for mode in MODES:
        trials = []
        for seed in SEEDS:
            for phase in PHASES:
                weight = tmp_path / f"{mode}_{seed}_{phase}.npz"
                weight.write_bytes(weight.name.encode())
                trials.append(dict(name=weight.stem, seed=seed, weights=str(weight), weights_sha=hash_file(weight)))
        plan = tmp_path / f"{mode}.json"
        write_json(plan, dict(trials=trials))
        tables[mode] = (plan, trials)

    def save(path, common, f, rows, **kw):
        path.mkdir()
        (path / "used_run.def").write_bytes(b"deck")
        (path / "days.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
        np.savez_compressed(path / "coupled.npz", **f)
        info = (
            common
            | kw
            | dict(
                daily=hash_file(path / "days.jsonl"), frames=hash_file(path / "coupled.npz"), closure=validate(f, rows)
            )
        )
        write_json(path / "run.json", info)
        return info

    for site, (sid, year, clock, days) in SITES.items():
        native, rows = artificial(site, False)
        alt, candidate_rows = artificial(site, True)
        receipt = tmp_path / f"receipt-{site}"
        receipt.mkdir()
        (receipt / "used_run.def").write_bytes(b"deck")
        restart, forcing = (tmp_path / f"{label}-{site}" for label in ("restart", "forcing"))
        restart.write_bytes(b"initial packet")
        forcing.write_bytes(b"forcing")
        common = dict(
            site=sid,
            year=year,
            initial_clock=clock,
            days=days,
            parameters=[1.0, 2.0, 3.0, 4.0],
            arjv=1.0,
            deck_sha256=hash_file(receipt / "used_run.def"),
            checkpoint_sha256=hash_file(restart),
            forcing_sha256=hash_file(forcing),
            vcmax_scale=1.0,
            rain=[1.0, 1, 1],
            restart=str(restart),
            forcing=str(forcing),
            receipt=str(receipt),
            runtime=dict(source_sha256="physics-sha", backend="cpu", x64=True),
            physics="physics-tree",
            scripts={"script": "hash"},
            head="head",
            fresh=False,
            seed=17,
        )
        if site == "109":
            source_receipt = common | dict(checkpoint=common["checkpoint_sha256"], forcing=common["forcing_sha256"])
            write_json(receipt / "run.json", source_receipt)
            archive = receipt
            daily_name, ledger_key = "days.jsonl", "ledger"
        else:
            write_json(receipt / "result.json", common | dict(parameter_readback=common["parameters"]))
            archive = tmp_path / f"history-{site}"
            archive.mkdir()
            source_receipt = {}
            daily_name, ledger_key = "daily.jsonl", "daily_sha256"
        previous = archive / daily_name
        previous.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
        zero = dict(archive=str(archive), days=days, daily_sha256=hash_file(previous))
        write_json(archive / "run.json", source_receipt | {ledger_key: zero["daily_sha256"]})
        save(
            live / f"{site}-control",
            common,
            native,
            rows,
            mode="control",
            weights=None,
            weights_sha=None,
            zero_change=zero,
        )

        for mode, (plan_path, trials) in tables.items():
            batch = live / f"{site}-{mode}"
            batch.mkdir()
            (batch / "used_run.def").write_bytes(b"deck")
            contract = {
                k: common[k]
                for k in ("days", "vcmax_scale", "rain", "checkpoint_sha256", "forcing_sha256", "deck_sha256")
            }
            contract.update(plan_sha256=hash_file(plan_path), site=site, mode=mode, source_sha256="physics-sha")
            entries = {}
            for trial in trials:
                name = trial["name"]
                if name == f"{mode}_17_A":
                    path = batch / name
                    save(
                        path,
                        common,
                        alt,
                        candidate_rows,
                        mode=mode,
                        weights=trial["weights"],
                        weights_sha=trial["weights_sha"],
                    )
                    entries[name] = dict(status="complete", directory=name, manifest=hash_file(path / "run.json"))
                elif name == f"{mode}_17_B":
                    entries[name] = dict(status="failed", directory=name, error="infeasible coupled ledger")
            write_json(batch / "batch.json", dict(contract=contract, plan=str(plan_path), trials=entries))
    return live


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    return fixture(tmp_path_factory.mktemp("monthly-live-summary"))


def test_verified_summary(example, tmp_path):
    output = tmp_path / "report"
    report = run(example, output)
    rows = report["rows"]
    assert len(rows) == 72
    assert sum(row["status"] == "complete" for row in rows) == 8
    rewet = next(row for row in rows if row["trial"] == "feedback_17_A" and row["scope"] == "rewet")
    assert rewet["first_day"] == 85 and rewet["last_day"] == 101
    assert rewet["GPP_gap_gC_m2"] == rewet["NPP_gap_gC_m2"] == 2
    assert rewet["GPP_alt_zero_days"] == 16
    assert rewet["AGB_end_gap_MgDM_ha"] == 2
    assert rewet["soil_temp_rmse_K"] > 0
    assert rewet["closure_alt_system_mm"] == 0
    fit = next(row for row in rows if row["trial"] == "feedback_17_A" and row["scope"] == "fit")
    assert fit["GPP_gap_gC_m2"] == 0 and fit["GPP_alt_zero_days"] == 84
    failed = next(row for row in rows if row["trial"] == "feedback_17_B")
    assert failed["status"] == "failed" and failed["error"] == "infeasible coupled ledger"
    assert "GPP_gap_gC_m2" not in failed
    assert json.loads((output / "live_summary.json").read_bytes()) == report
    with (output / "live_summary.csv").open(encoding="utf8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == len(rows)


def test_manifest_tampering_detected(example, tmp_path):
    path = example / "109-feedback" / "feedback_17_A" / "run.json"
    raw = path.read_bytes()
    try:
        path.write_bytes(raw + b" ")
        with pytest.raises(ValueError, match="manifest"):
            run(example, tmp_path / "corrupt-report")
    finally:
        path.write_bytes(raw)


def test_plan_tampering_detected(example, tmp_path):
    path = example.parent / "feedback.json"
    raw = path.read_bytes()
    try:
        path.write_bytes(raw + b" ")
        with pytest.raises(ValueError, match="plan SHA"):
            run(example, tmp_path / "bad-plan")
    finally:
        path.write_bytes(raw)
