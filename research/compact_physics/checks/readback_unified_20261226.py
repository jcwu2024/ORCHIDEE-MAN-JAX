"""Offline recheck of the station, intervention and annual observation receipts.

From the Compact checkout run with ORCJAX, -B, this file and the shared project
root. No model imports, unpickling, directory discovery or file writes. State
comparisons against the native packets are asserted from the paired receipts.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from readback_freeze_20261226 import TEN, daily, digest, pack, read, same, sealed, targets

if not __debug__:
    raise RuntimeError("Run without -O")

TABLE = Path(__file__).resolve().parents[1] / "UNIFIED_RUNS.tsv"
PANEL = {"249.0-113.0", "141.0-075.0", "101.0-117.0", "021.0-111.0", "101.0-091.0", "221.0-089.0", "285.0-089.0"}


def read_manifest(x):
    rows = {}
    for r in csv.DictReader(TABLE.read_text(encoding="utf8").splitlines(), delimiter="\t"):
        name = r["name"]
        assert name == Path(name).name and (x / name).resolve().parent == x.resolve()
        pin = r["sha256"]
        if r["stage"] == "failed":
            item = read(x / name / "failure.json", pin)
            assert "error" in item and not (x / name / "complete.json").exists()
            continue
        item = sealed(x / name, pin)
        assert item["commit"] == r["commit"] and item["site"] == r["site"] and item["arm"] == r["arm"]
        assert not item["training_ready"] and not item.get("registered", False)
        assert name not in rows
        rows[name] = (r["stage"], pin, item)
    return rows


def balanced(a):
    assert a.shape == (18250, 10) and a.dtype == np.float64 and np.isfinite(a).all()
    npp = a[:, 0] - a[:, 4] - a[:, 5] - a[:, 1]
    live = np.diff(np.r_[0.0, a[:, 6]]) - a[:, 7] + a[:, 8] + a[:, 9] - a[:, 1]
    assert a[0, 7] > 0 and not a[1:, 7].any() and max(abs(npp).max(), abs(live).max()) < 1e-8


def physical(folder, source):
    assert not source["control"]["bits_different"]
    a = None
    for mode in ("plain", "labels"):
        run = source["runs"][mode]
        for name, pin in run["files"].items():
            assert digest(folder / mode / (name + ".npz")) == pin
        q = pack(folder / mode / "daily.npz", run["files"]["daily"])
        assert len(q) == 33 and q["carbon.valid"].all() and q["ledger.heat_min"].min() > 273.15
        np.testing.assert_array_equal(q["clock"], 48 * np.arange(1, 18251))
        trial = np.column_stack(
            [
                q["obs"],
                q["carbon.live_carbon"],
                np.r_[run["amount"], np.zeros(18249)],
                q["carbon.death"],
                q["carbon.turnover"],
            ]
        )
        balanced(trial)
        if a is not None:
            same(a, trial)
        a = trial
    return a


def comparison(report, full, model):
    balanced(full)
    gap = np.abs(model - full)
    over = np.sum(np.any(gap > 1e-8, axis=1))
    zero = np.sum((full[:, 0] == 0) != (model[:, 0] == 0))
    day = report["daily"]
    assert int(over) == day["over_days"] and int(zero) == day["zero_mismatch"]
    assert day["passed"] == (not over and not zero)
    assert dict(zip(TEN, gap.max(0).tolist(), strict=True)) == day["by_field"]
    assert gap[364::365, 2:4].max(0).tolist() == report["max_abs_year_end"]
    assert len(report["annual"]) == 50 and len(report["phase_states"]) == 101
    assert report["phase_beyond"] == sum(a["beyond"] for a in report["phase_states"].values())
    assert [int(y) for y, r in report["annual"].items() if not r["passed"]] == report["invalid_years"]
    for i, y in enumerate(map(str, range(1961, 2011))):
        row = report["annual"][y]
        assert row["january"]["fields"] == 9 and row["state"]["fields"] == 44
        assert row["passed"] == (row["daily"]["passed"] and not (row["january"]["beyond"] or row["state"]["beyond"]))
        assert (
            row["native"] == full[364 + 365 * i, 2:4].tolist() and row["compact"] == model[364 + 365 * i, 2:4].tolist()
        )
    assert report["native_match"] == bool(
        day["passed"]
        and not report["invalid_years"]
        and not any(report["origin"][k]["beyond"] for k in ("step1", "day1"))
    )
    assert report["passed"] == bool(report["trace_and_regression"] and report["native_match"])
    actual, expected = (z[364::365, 2:4] for z in (model, full))
    inc = np.diff(actual, axis=0, prepend=np.zeros((1, 2))) - np.diff(expected, axis=0, prepend=np.zeros((1, 2)))
    assert inc.tolist() == report["growth"]["increment_delta"]
    for k, lo, hi in (("full", 0, 50), ("early", 0, 35), ("late", 35, 50)):

        def stock_change(z):
            return z[hi - 1] - (z[lo - 1] if lo else np.zeros(2))

        diff = stock_change(actual) - stock_change(expected)
        assert report["growth"]["windows"][k]["net_change_bias"] == diff.tolist()
    return bool(report["passed"] and not report["phase_beyond"])


def native_folder(root, receipt):
    site = receipt["site"]
    camp = receipt["campaign"] or "multisoil_631620da"
    assert camp in ("multisoil_631620da", "expand_837c9fb5")
    parent = root / "outputs/research/monthly_coarse_graining" / camp / "sites" / site
    return parent / ("native-02" if site in ("221.0-087.0", "221.0-089.0", "281.0-089.0") else "native-01")


def station(root, path, receipt):
    native = native_folder(root, receipt)
    source = sealed(path / "physical", receipt["physical"][1])
    pair = sealed(path / "pair", receipt["pair"][1])
    assert pair["identity"] == source["identity"] == receipt["identity"]
    assert pair["candidate_sha"] == receipt["physical"][1] and pair["selection"] == receipt["selection"]
    full = daily(native, pair)
    model = physical(path / "physical", source)
    passed = comparison(pair, full, model)
    assert passed == receipt["passed"] == (receipt["selected"] == "compact")
    chosen = pack(path / "pair/selected.npz", pair["selection"])["days"]
    same(chosen, model if passed else full)
    if passed:
        r = sealed(path / "reader", receipt["reader"][1])
        assert r["pair"] == receipt["pair"] and r["reader_passed"]
        for end in (1995, 2010):
            checks = r["checks"][str(end)]
            assert (
                checks["days"] == 365 * (end - 1960)
                and set(checks["batch"]) == {"conditional", "joint"}
                and checks["fields"] == 15
            )
    return full, model


def observed(root, x, rows, path, receipt, base):
    name, pin = receipt["capture"]
    cycle = sealed(x / name, pin)
    assert cycle["passed"] and receipt["reader_passed"] and receipt["station"] == cycle["station"]
    assert receipt["identity"] == cycle["identity"] == rows[cycle["station"][0]][2]["identity"]
    assert receipt["days"] == 730 and receipt["clock"] == [1, 35040]
    assert set(receipt["batch"]) == {"conditional", "joint"}
    assert digest(path / "targets.npz") == receipt["targets"]
    journal = pack(path / "journal.npz", receipt["journal"])
    same(journal.pop("daily"), base[:730])
    fields = targets(journal, base[:730], 1)
    # D5-cache-2 stores byte planes of unsigned words. Recreate these
    # independently from the observed phase, without the training reader.
    assert receipt["format"] == "D5-cache-2"
    encoded = pack(path / "targets.npz", receipt["targets"])
    assert encoded.keys() == {"bits__" + k for k in fields}
    for k, v in fields.items():
        assert v.dtype == np.dtype("<f8")
        words = np.ascontiguousarray(v).view("<u8").reshape(-1, v.shape[2] if v.ndim == 3 else 1).T
        for _ in range({"stempdiag": 2, "qsurf": 1}.get(k, 0)):
            words = np.diff(words, axis=1, prepend=np.zeros_like(words[:, :1]))
        planes = np.ascontiguousarray(words).view(np.uint8).reshape(-1, 8).T.reshape((8, *v.shape))
        same(encoded["bits__" + k], planes)
    assert cycle["restart"]["clock"] == 17520
    assert digest(x / name / "restart.npz") == cycle["restart"]["file"]
    dec = cycle["observe"]["1961"]["final"]
    assert dec == cycle["restart"]["state"] == cycle["plain"]["1961"]["final"]
    for year, lo in (("1961", 0), ("1962", 365)):
        logs = [cycle[key][year] for key in (("plain", "observe", "reload") if lo else ("plain", "observe"))]
        for log in logs:
            assert log["matches"] and log["day1"]["identical"]
            if lo:
                assert log["from_state"] == dec
            for n in range(1, 14):
                k = str((lo + 1 + 28 * n) * 48)
                assert log[k] == logs[0][k]
        for mode in ("plain", "observe", "reload") if lo else ("plain", "observe"):
            trace = pack(x / name / f"{mode}-{year}.npz", cycle[mode][year]["file"])
            same(trace.pop("days"), base[lo : lo + 365])
            assert trace.keys() == (journal.keys() if mode != "plain" else set())
            for k, a in trace.items():
                same(a, journal[k][lo * 48 : (lo + 365) * 48])
    folder = x / receipt["station"][0] / "physical"
    v = rows[receipt["station"][0]][2]["physical"][1]
    lab = sealed(folder, v)["runs"]["labels"]
    reference = pack(folder / "labels/labels-1965.npz", lab["files"]["labels-1965"], fields)
    count = 0
    for k, a in fields.items():
        gap = np.abs(reference[k][:730] - a)
        assert gap.max() == receipt["targets_vs_unified"]["absolute"][k]
        count += int(np.sum(gap > 1e-8 + 1e-10 * np.abs(a)))
    assert count == receipt["targets_vs_unified"]["beyond"]
    assert sum(v.size for v in fields.values()) == receipt["targets_vs_unified"]["samples"] == 901550
    outcome = {"days": 730, "fields": len(fields), "vs_unified_exceedances": count}
    if receipt["site"] == "141.0-075.0":
        native = native_folder(root, receipt)
        old = native.parent / "labels-01"
        lab = sealed(old, receipt["original_labels"])
        block = old / "base" / "1965"
        legacy = pack(block / "labels.npz", sealed(block, lab["arms"]["base"]["1965"]["report"])["labels"], fields)
        total = 0
        for k, a in fields.items():
            gap = np.abs(legacy[k][:730] - a)
            assert gap.max() == receipt["targets_vs_legacy"]["absolute"][k]
            total += int((gap > 1e-8 + 1e-10 * abs(a)).sum())
        assert total == receipt["targets_vs_legacy"]["beyond"]
        (event,) = read(x / "target-events.json", EXTRAS["target-events.json"])[receipt["site"]]["rows"]
        i, j = divmod(event["clock"] - 1, 48)
        assert event["day"] == i + 1 and event["year"] == 1961
        t, a, b = [float(z[event["name"]][i, j, event["layer"] - 1]) for z in (fields, legacy, reference)]
        assert a == event["legacy"] and b == event["unified"]
        assert abs(b - a) > 1e-8 + 1e-10 * abs(a) and max(abs(t - a), abs(t - b)) <= 1e-8 + 1e-10 * abs(t)
        outcome.update(
            vs_legacy_exceedances=total, disagreement=dict(clock=event["clock"], native=t, legacy=a, unified=b)
        )
    return outcome


def heat(x, path, report):
    name, pin = report["capture"]
    cycle = sealed(x / name, pin)
    counts = {}
    for year, offset in (("1961", 48), ("1962", 0)):
        trace = pack(x / name / f"observe-{year}.npz", cycle["observe"][year]["file"])
        trace["mc"] = trace["moisture"]
        row = report["years"][year]
        counts[year] = {}
        for mode in ("legacy", "phase"):
            if mode not in row:
                continue
            check = row[mode]
            assert not check["end"]["bits_different"] and not check["control"]["bits_different"]
            fields = pack(path / f"{mode}-{year}.npz", check["steps"])
            if mode == "phase":
                masks = []
                for data, start in ((trace, offset), (fields, 0)):
                    masks.append(
                        np.stack(
                            (
                                data["temperature"][start:].min(axis=1) <= 274.15,
                                data["frozen"][start:].max(axis=1) > 0,
                                data["surface"][start:] <= 273.15,
                            )
                        )
                    )
                counts[year]["native_events"] = masks[0].sum(1).tolist()
                counts[year]["changed_masks"] = (masks[0] != masks[1]).sum(1).tolist()
                bad_flux = np.isin(trace["clock"][offset:], check["vs_native"]["flux_steps"])
                counts[year]["coincident"] = (masks[0] & bad_flux).sum(1).tolist()
            beyond = 0
            for k, a in fields.items():
                ref = trace[k][offset:]
                gap = np.abs(a - ref)
                assert gap.max() == check["vs_native"]["absolute"][k]
                over = gap > 1e-8 + 1e-10 * np.abs(ref)
                beyond += int(over.sum())
                if k == "soilflx":
                    steps = trace["clock"][offset:][over]
                    assert steps.tolist() == check["vs_native"]["flux_steps"]
                    counts[year][mode] = len(steps)
                    if offset == 0:
                        assert steps[(steps >= 17569) & (steps <= 18912)].tolist() == check["january"]["flux_steps"]
            assert beyond == check["vs_native"]["beyond"]
        if "legacy" in row:
            old, new = (set(row[m]["vs_native"]["flux_steps"]) for m in ("legacy", "phase"))
            assert row["attribution"] == dict(
                shared=sorted(old & new), only_legacy=sorted(old - new), only_unified=sorted(new - old)
            )
    assert report["passed"] == all(not year["phase"]["vs_native"]["beyond"] for year in report["years"].values())
    return counts


def history(x, rows, path, r):
    name, pin = r["heat"]
    assert rows[name][:2] == ("heat", pin)
    heat_run = rows[name][2]
    assert r["site"] == heat_run["site"] == "249.0-113.0" and r["capture"] == heat_run["capture"]
    assert r["observations_neutral"] and not r["control"]["bits_different"]
    assert all(not r[k]["end"]["bits_different"] for k in ("plain", "observe"))
    name, pin = r["capture"]
    assert rows[name][:2] == ("capture", pin)
    trace = pack(x / name / "observe-1961.npz", rows[name][2]["observe"]["1961"]["file"])
    trace["mc"] = trace["moisture"]
    old = pack(path / "legacy-1961.npz", r["steps"])
    beyond = 0
    for k, v in old.items():
        actual = trace[k][48:]
        gap = abs(actual - v)
        over = gap > 1e-8 + 1e-10 * abs(actual)
        beyond += int(over.sum())
        assert gap.max() == r["vs_native"]["absolute"][k]
        if k == "soilflx":
            assert trace["clock"][48:][over].tolist() == r["vs_native"]["flux_steps"]
    assert beyond == r["vs_native"]["beyond"]
    before = set(r["vs_native"]["flux_steps"])
    after = set(heat_run["years"]["1961"]["phase"]["vs_native"]["flux_steps"])
    assert r["attribution"] == dict(
        shared=sorted(before & after), only_legacy=sorted(before - after), only_unified=sorted(after - before)
    )
    return {k: len(v) for k, v in r["attribution"].items()}


def stock_response(perturbed, base):
    """Annual changes in stocks and the flux terms accounting for the live-carbon difference."""
    difference = (perturbed - base).reshape(50, 365, 10)
    effect = difference[:, -1, :]
    sums = difference.sum(axis=1)
    change = np.diff(effect[:, 6], prepend=[0.0])
    residual = change - sums[:, 1] - sums[:, 7] + sums[:, 8] + sums[:, 9]
    assert abs(residual).max() < 1e-8
    return dict(
        agb=effect[:, 2].tolist(),
        bgb=effect[:, 3].tolist(),
        live=effect[:, 6].tolist(),
        gpp=sums[:, 0].tolist(),
        npp=sums[:, 1].tolist(),
        mortality=sums[:, 8].tolist(),
        turnover=sums[:, 9].tolist(),
        live_increment=change.tolist(),
        max_balance_residual=float(abs(residual).max()),
    )


def response(root, x, rows, path, report, baseline):
    days = []
    last = "-"
    parent = report["station"]
    assert rows[parent[0]][:2] == ("station", parent[1])
    base = rows[parent[0]][2]
    assert (base["identity"], base["site"]) == (report["base_identity"], report["site"])
    assert base["reference"] == report["reference"] and base["inputs"] == report["inputs"]
    source = native_folder(root, base)
    original = sealed(source, report["reference"])
    assert len(report["segments"]) == 10
    multiplier = {"vcmax25_plus": 1.1, "vcmax25_minus": 0.9}[report["arm"]]
    for name, pin in report["segments"]:
        assert rows[name][:2] == ("native", pin)
        segment = rows[name][2]
        assert segment["identity"] == report["identity"] and segment["previous"] == parent
        assert segment["first_clock"] == 17520 * len(days) + 1 and len(segment["years"]) == 5
        for k in ("arm", "site", "deck", "physics", "inputs", "parameters", "arjv", "station"):
            assert segment[k] == report[k]
        for y, token in segment["years"].items():
            folder = x / name / y
            year = read(folder / "year.json", token)
            other = read(source / y / "year.json", original["years"][y])
            for k in (
                "year",
                "co2",
                "forcing_sha256",
                "first_forcing",
                "site",
                "arjv",
                "njsc",
                "initial_clock",
                "last_clock",
            ):
                assert year[k] == other[k]
            params = list(other["parameters"])
            params[0] *= multiplier
            assert year["parameters"] == params and year["before"]["VCMAX25"] == params[0]
            assert year["initial_clock"] == 17520 * len(days) and year["last_clock"] == 17520 * (len(days) + 1)
            if report["full"]:
                assert report["annual"][y]["pin"] == token
            if y == "1961":
                assert year["cold"]["mode"] == "cold_start_no_restart" and year["cold"]["initial_carbon"] == 0
                assert digest(folder / "step1.pkl") == year["cold"]["first_half_hour_sha"]
                assert digest(source / y / "used_run.def") == other["deck_sha256"]
                original_lines, actual = [(d / "used_run.def").read_bytes().splitlines() for d in (source / y, folder)]
                changes = [b for a, b in zip(original_lines, actual, strict=True) if a != b]
                assert changes == [("VCMAX25__00014 = " + format(params[0], ".17g")).encode()]
            link = json.loads((folder / "link.json").read_bytes())
            assert int(y) == 1961 + len(days) and link["annual"] == token and link["previous"] == last
            assert year["parameters"] == report["parameters"] and year["arjv"] == report["arjv"]
            assert year["before"] == year["after"] and year["fields"] == TEN
            assert digest(folder / "used_run.def") == report["deck"] == year["deck_sha256"]
            for key, file in (("first_sha", "day1.pkl"), ("final", "final.pkl"), ("daily", "days.npy")):
                assert digest(folder / file) == year[key]
            days.append(np.load(folder / "days.npy", allow_pickle=False))
            assert days[-1].shape == (365, 10)
            last = token
        assert segment["last_clock"] == 17520 * len(days) and segment["through"] == 1960 + len(days)
        assert days[-1][-1, 6] == segment["closing_live"]
        parent = [name, pin]
    assert len(days) == 50
    full = np.concatenate(days)
    balanced(full)
    effect = stock_response(full, baseline[0])
    if not report["trajectory_passed"]:
        assert report["selected"] == "full_jax" and report["events"] and "batch" not in report
        same(pack(path / "selected.npz", report["selection"])["days"], full)
        if not report["full"]:
            assert "response" not in report and "daily" not in report and not report["passed"]
            assert report["events"][0]["stage"] == "runtime"
            assert report["events"][0]["details"]["year"] == report["runs"]["plain"]["active"]
            for mode, item in report["runs"].items():
                assert "daily" not in item["files"]
                for name, token in item["files"].items():
                    assert digest(path / "physical" / mode / (name + ".npz")) == token
            return dict(passed=False, engine="full_jax", events=report["events"], native_annual=effect)
    model = physical(path / "physical", report)
    status = report.get("comparison_passed", report["passed"])
    assert comparison(dict(report, passed=status), full, model) == report["trajectory_passed"]
    truth, estimate = full - baseline[0], model - baseline[1]
    assert truth[-1, 2:4].tolist() == report["response"]["native_end"]
    assert estimate[-1, 2:4].tolist() == report["response"]["unified_end"]
    assert (estimate - truth)[-1, 2:4].tolist() == report["response"]["end_delta"]
    assert np.abs(estimate - truth).max(0).tolist() == report["response"]["max_abs_difference"]
    assert ("batch" in report) == report["trajectory_passed"]
    if report["trajectory_passed"]:
        assert set(report["batch"]) == {"conditional", "joint"}
    for i, series in enumerate((full, model)):
        assert ((series[:, 0] == 0) != (baseline[i][:, 0] == 0)).sum() == report["response"]["gpp_mask_changes"][i]
    assert (
        report["response"]["growth"]["increment_delta"]
        == (
            np.diff(estimate[364::365, 2:4], axis=0, prepend=np.zeros((1, 2)))
            - np.diff(truth[364::365, 2:4], axis=0, prepend=np.zeros((1, 2)))
        ).tolist()
    )
    result = dict(agbbgb_change=truth[-1, 2:4].tolist(), passed=report["trajectory_passed"])
    result.update(native_annual=effect, unified_annual=stock_response(model, baseline[1]))
    if report["site"] == "141.0-075.0" and report["arm"] == "vcmax25_plus":
        old = report["legacy"]
        archived = source.parent / "labels-01"
        header = sealed(archived, old["pin"])
        ref = []
        for i, end in enumerate(map(str, range(1965, 2011, 5))):
            folder = archived / report["arm"] / end
            block = sealed(folder, header["arms"][report["arm"]][end]["report"])
            meta = block["header"]["link"]
            assert meta["params"] == report["parameters"] and meta["arjv"] == "fixed_at_base"
            assert meta["inputs"] == report["inputs"] and meta["site"] == report["site"]
            data = pack(
                folder / "labels.npz",
                block["labels"],
                ("clock", "obs", "carbon.live_carbon", "carbon.death", "carbon.turnover"),
            )
            np.testing.assert_array_equal(data["clock"], (i * 1825 + np.arange(1, 1826)) * 48)
            seed = np.zeros(1825)
            if i == 0:
                seed[0] = report["runs"]["plain"]["amount"]
            ref.append(
                np.column_stack(
                    (data["obs"], data["carbon.live_carbon"], seed, data["carbon.death"], data["carbon.turnover"])
                )
            )
        warm = np.concatenate(ref)
        balanced(warm)
        for key, a in (("versus_full", full), ("versus_unified", model)):
            delta = abs(warm - a)
            over = (delta > 1e-8).any(1)
            zero = (warm[:, 0] == 0) != (a[:, 0] == 0)
            bad = np.flatnonzero(over | zero)
            assert int(over.sum()) == old[key]["over_days"] and int(zero.sum()) == old[key]["zero_mismatch"]
            assert dict(zip(TEN, delta.max(0).tolist(), strict=True)) == old[key]["by_field"]
            assert (int(bad[0]) + 1 if len(bad) else None) == old[key]["first_failed_day"]
            assert old[key]["passed"] == (len(bad) == 0)
        result["historical_daily"] = old["versus_full"]
    return result


def legacy_labels(root, x, rows, report):
    """Count differing values and signs of zero independently of the D5 implementation."""
    name, pin = report["station"]
    station = rows[name][2]
    assert rows[name][:2] == ("station", pin) and station["site"] == report["site"]
    folder = x / name / "physical"
    current = sealed(folder, station["physical"][1])["runs"]["labels"]
    old = native_folder(root, report).parent
    d2 = report["site"] == "021.0-111.0"
    suffix = "03" if d2 else ("01" if report["campaign"] else "02")
    warm = old / ("labels-" + suffix)
    labels = sealed(warm, report["labels"])
    ctrl = sealed(old / ("control-" + suffix), report["historical_control"])
    assert ctrl["passed"] and ctrl["labels"] == report["labels"]
    if d2:
        archived = old.parents[2] / "teacher50_e5c0e4eb" / report["site"]
        original = sealed(archived / "replay01", report["legacy_input"]["replay"])
        assert not report["d2"]["bits_different"] and not report["legacy_input"]["bits_different"]
    total = changed = absolute = mixed = 0
    for y in map(str, range(1965, 2011, 5)):
        ref = warm / "base" / y
        info = sealed(ref, labels["arms"]["base"][y]["report"])
        materials = [("labels", "labels", "labels-" + y), ("state", "end", y)]
        if y == "1965":
            materials.append(("day1", "day1", "day1"))
        if d2:
            pilot = archived / "labels01/base" / y
            header = sealed(pilot, original["blocks"][y]["report"])
        for key, old_name, new_name in materials:
            baseline = pack(ref / (old_name + ".npz"), info[key])
            values = pack(folder / "labels" / (new_name + ".npz"), current["files"][new_name])
            if key != "labels":
                values = {k: v for k, v in values.items() if k.startswith("column.")}
            if d2:
                assert digest(pilot / (old_name + ".npz")) == header[key] == info[key]
            assert baseline.keys() == values.keys()
            assert len(values) == (54 if key == "labels" else 45)
            bad = 0
            for k, a in baseline.items():
                b = values[k]
                assert a.dtype == b.dtype and a.shape == b.shape
                total += a.size
                if a.dtype.kind != "f":
                    same(a, b)
                    continue
                assert a.dtype == np.float64
                changed += int((a.view("u8") != b.view("u8")).sum())
                diff = np.abs(a - b)
                absolute += int((diff > 1e-8).sum())
                if key == "labels" and k in report["targets"][y]["absolute"]:
                    bad += int((diff > 1e-8 + 1e-10 * np.abs(a)).sum())
            if key == "labels":
                assert bad == report["targets"][y]["beyond"]
                mixed += bad
    assert total == report["legacy"]["values"] == 30372884
    assert changed == report["legacy"]["bits_different"] and not report["legacy"]["zero_days"]
    assert absolute == report["legacy"]["above_absolute"] and mixed == report["target_excess"]
    assert report["legacy_compatible"] == (changed == 0)
    return dict(historical_bits_changed=changed, legacy_excess=absolute, target_excess=mixed)


EXTRAS = {
    "native-boundary-249.json": "d9f47ef98de67884632e81bdbbdb936b29b3b1278dd04909665675c325ef94f4",
    "reader-controls-D5.json": "38a41419c36f32def8370d78bd86f984a060b10b57cc7d373710f408ddd9f732",
    "reader-controls-D6.json": "42df8dd0b8d70a371286f11ddbb92bfbf6788dba324f8aec346cf9124d47df42",
    "target-events.json": "cb8bee3e7b9aa9d998a297423d9c3b32feafad9a4df562f9af42fdebcd1320d8",
    "heat-events-141.0-075.0.json": "8f419b221afa9bbc7a4f0fadea33e65e8282d7e9f797d6ead956b460c8e1a0da",
    "heat-events-249.0-113.0.json": "8b850dce47f2c00d7a8b1a2257217774f83bdfe928cebf51f0895ae12004ec58",
}


def extra_controls(x, rows, out):
    extras = {k: read(x / k, v) for k, v in EXTRAS.items()}
    doc = extras["native-boundary-249.json"]
    assert doc["site"] == "249.0-113.0"
    root = x.parents[3]
    out["native_boundary"] = {}
    for arm, factor in (("base", 1.0), ("vcmax25_plus", 1.1), ("vcmax25_minus", 0.9)):
        data = doc["annual"][arm]
        out["native_boundary"][arm] = {}
        for year, clock, key in (("1990", 525600, "final"), ("1991", 525648, "first_sha")):
            q = data[year]
            folder = root / q["parent"]
            assert folder.resolve().is_relative_to(root.resolve())
            run = sealed(folder, q["report"])
            assert run["site"] == doc["site"] and q["annual"] == run["years"][year]
            y = read(folder / year / "year.json", q["annual"])
            assert y[key] == q["packet"] == digest(folder / year / q["file"])
            assert y["parameters"][0] == q["parameter"] == factor * doc["annual"]["base"][year]["parameter"]
            assert y["arjv"] == q["ARJV"] == doc["annual"]["base"][year]["ARJV"]
            assert y["forcing_sha256"] == q["forcing"] == doc["annual"]["base"][year]["forcing"]
            assert np.shape(q["thermal"]) == (32, 2) and q["min_K"] == np.min(q["thermal"]) and q["clock"] == clock
            assert np.shape(q["ice"]) == (11,) and max(q["ice"]) == q["max_ice"] == q["snow"] == 0
            out["native_boundary"][arm][year] = q["min_K"]
    consumers = {}
    for group in ("D5", "D6"):
        arm = extras[f"reader-controls-{group}.json"]
        for site, r in arm["checks"].items():
            assert site not in consumers and r["days"] == 18250
            name, stage, record = next((n, tag, v) for n, (tag, pin, v) in rows.items() if pin == r["station"])
            assert record["campaign"] == arm["campaign"] and r["selected"] == record["selected"]
            assert site == record["site"] and stage in ("station", "fallback")
            consumers[site] = r["selected"]
            if stage == "station":
                reader = sealed(x / name / "reader", record["reader"][1])
                for year in ("1995", "2010"):
                    assert r[year] == reader["checks"][year]["batch"]
            else:
                assert r["example_rejected"]
    assert len(consumers) == 14
    assert set(consumers) == PANEL | set(out["fallback"])
    assert set(out["fallback"]) == {
        "221.0-087.0",
        "281.0-089.0",
        "297.0-089.0",
        "177.0-095.0",
        "281.0-087.0",
        "323.0-083.0",
        "319.0-073.0",
    }
    out["consumers"] = consumers
    for site, doc in extras["target-events.json"].items():
        assert len(doc["rows"]) == out["compat"][site]["target_excess"]
        assert all(abs(q["unified"] - q["legacy"]) > 1e-8 + 1e-10 * abs(q["legacy"]) for q in doc["rows"])
        assert any(pin == doc["compat"] and tag == "compat" and r["site"] == site for tag, pin, r in rows.values())
    for site in ("141.0-075.0", "249.0-113.0"):
        q = extras[f"heat-events-{site}.json"]
        for year, group in q.items():
            count = out["heat"][site][year]
            for mode in ("phase", "legacy"):
                if mode in count:
                    assert len(group[mode]["violations"].get("soilflx", [])) == count[mode]
        assert all(not any(out["heat"][site][year]["changed_masks"]) for year in q)


def boundary(x, rows, path, report):
    parent, pin = report["response_run"]
    assert rows[parent][:2] == ("response", pin)
    linked = rows[parent][2]
    assert linked["identity"] == report["identity"] and report["segments"] == linked["segments"]
    assert not report["admitted"] and not linked["full"] and linked["selected"] == "full_jax"
    (rejection,) = linked["events"]
    assert rejection == report["rejection"] and rejection["reason"] == "icy_year_boundary"
    clock = rejection["clock"]
    assert rejection["details"]["max_ice"] == 0 and clock == (report["year"] - 1960) * 17520
    source = pack(x / parent / "selected.npz", report["selected_parent"])["days"]
    files = report["files"]
    own = pack(path / "days.npz", files["days"])["days"]
    assert own.shape == (366, 10)
    ref = source[clock // 48 - 365 : clock // 48 + 1]
    for label, u in (("daily", slice(0, 365)), ("next_day", slice(365, 366))):
        gaps = abs(own[u] - ref[u])
        assert report[label]["by_field"] == dict(zip(TEN, gaps.max(0).tolist(), strict=True))
        assert report[label]["over_days"] == np.sum((gaps > 1e-8).any(1))
        assert report[label]["zero_mismatch"] == int(((own[u, 0] == 0) != (ref[u, 0] == 0)).sum())
    for phase, which, delta in (("december", "diagnostic-dec", 0), ("january", "diagnostic-jan", 48)):
        state = pack(path / (which + ".npz"), files[which])
        assert state["column.clock"] == clock + delta and report[phase]["fields"]["fields"] == 44
        if not delta:
            assert state["column.fast.thermal.ptn"].min() == rejection["details"]["minimum_K"]
            assert state["frozen"].max() == 0 and 273.15 < rejection["details"]["minimum_K"] <= 274.15
    assert not report["compact"]["control"]["bits_different"] and not report["compact"]["end"]["bits_different"]
    assert report["plain"]["day1"] == report["observe"]["day1"] and report["observe"]["day1"]["identical"]
    assert report["plain"]["from_state"] == report["observe"]["from_state"]
    actual = pack(path / "compact.npz", files["compact"])
    raw = pack(path / "native.npz", files["native"])
    np.testing.assert_array_equal(raw["clock"], clock + np.arange(1, 49))
    assert not raw["snowdz"].any()
    bad = 0
    for key, v in actual.items():
        d = abs(raw[key] - v)
        bad += int((d > 1e-8 + 1e-10 * abs(raw[key])).sum())
        assert v.shape == raw[key].shape and d.max() == report["steps"]["absolute"][key]
    assert len(actual) == 16 and report["steps"]["beyond"] == bad
    masks = []
    for q in (raw, actual):
        masks.append(
            dict(
                thermal=raw["clock"][q["temperature"].min(axis=1) <= 274.15].tolist(),
                hydro=raw["clock"][q["frozen"].max(axis=1) > 0].tolist(),
            )
        )
    assert masks[0] == masks[1]
    return dict(
        year=report["year"],
        state_excess=[report[k]["fields"]["beyond"] for k in ("december", "january")],
        next_day_steps=len(raw["clock"]),
        step_excess=bad,
        admitted=False,
        clocks=masks[0],
    )


def check_capacity(x, rows, r):
    name, pin = r["response_run"]
    assert rows[name][:2] == ("response", pin)
    rec = rows[name][2]
    assert r["identity"] == rec["identity"] and not r["admitted"] and not rec["trajectory_passed"]
    src = pack(x / name / "selected.npz", rec["selection"])["days"]
    days = pack(x / name / "physical/plain/daily.npz", rec["runs"]["plain"]["files"]["daily"])
    assert r["water_capacity"] == 4.18e6 and set(r["years"]) == {str(y) for y in range(2006, 2011)}
    out = {}
    for y, q in r["years"].items():
        end = pack(x / name / f"physical/plain/{y}.npz", rec["runs"]["plain"]["files"][y])
        a, b = q["native"], q["compact"]
        for k, v in (
            ("mc", "column.fast.soil.soil.mc"),
            ("temperature", "column.fast.thermal.ptn"),
            ("capacity", "column.fast.thermal.pcapa_en"),
        ):
            np.testing.assert_array_equal(b[k], end[v].squeeze())
        assert np.min(a["temperature"]) > 274.15 and np.min(b["temperature"]) > 274.15
        for h in (a, b):
            assert h["layer"][11:] == [h["mc"][-1]] * 21
        delta = np.asarray(b["capacity"]) - a["capacity"]
        limit = 1e-8 + 1e-10 * np.abs(a["capacity"])
        calc = 4.18e6 * (np.asarray(b["layer"]) - a["layer"])
        assert abs(delta).max() == q["peak"] == rec["annual"][y]["state"]["absolute"]["column.fast.thermal.pcapa_en"]
        assert abs(delta - calc[:, None]).max() == q["residual"]
        assert [(i + 1, (1, 14)[j]) for i, j in np.argwhere(abs(delta) > limit)] == [
            (e["level"], e["slot"]) for e in q["excess"]
        ]
        lo = (int(y) - 1961) * 365
        sl = slice(lo, lo + 365)
        diff = days["carbon.live_carbon"] - src[:, 6]
        assert (1 + np.flatnonzero(abs(diff[sl]) > 1e-8)).tolist() == q["excess_days"]
        assert (1 + np.flatnonzero(days["ledger.heat_min"][sl] <= 274.15)).tolist() == q["phase_days"]
        assert diff[lo - 1] == q["live_open"] and diff[lo + 364] == q["live_end"]
        npp = days["obs"][sl, 1] - src[sl, 1]
        mortality = days["carbon.death"][sl] - src[sl, 8]
        turnover = days["carbon.turnover"][sl] - src[sl, 9]
        for v, k in ((npp, "npp"), (mortality, "mortality"), (turnover, "turnover")):
            assert v.sum() == q[k]
        residual = diff[sl] - q["live_open"] - np.cumsum(npp - mortality - turnover)
        assert abs(residual).max() == q["max_balance_residual"] < 1e-8
        out[y] = dict(excess=len(q["excess"]), days=len(q["excess_days"]), residual=q["residual"])
    return out


def profiles(root, x, rows, path, r, daily0):
    """Recompute the discrepancy list, including the independent native profile reference."""
    year = r["through"]
    page, pin = r["station"]
    assert rows[page][:2] == ("station", pin)
    base = rows[page][2]
    site = base["site"]
    assert r["site"] == site and r["identity"] == base["identity"]
    name, pin = r["comparison"]
    assert rows[name][:2] == ("compat", pin) and rows[name][2]["labels"] == r["original"]
    assert rows[name][2]["station"] == r["station"]
    native = native_folder(root, base)
    source = sealed(native, base["reference"])
    assert r["annual"] == source["years"][str(year)]
    annual = read(native / str(year) / "year.json", r["annual"])
    assert annual["first_sha"] == r["initial"] == digest(native / str(year) / "day1.pkl")
    assert r["observations_neutral"]
    lo = (year - 1961) * 365
    assert r["first_clock"] == lo * 48 + 49 and r["last_clock"] == (lo + 365) * 48
    for mode in ("plain", "observe"):
        assert not r[mode]["delta"]["bits_different"] and r[mode]["final"] == annual["final_state"]
        for n in range(1, 14):
            clock = str((lo + 1 + 28 * n) * 48)
            assert r[mode][clock] == r["plain"][clock]
    journal = pack(path / "journal.npz", r["journal"])
    same(journal.pop("days"), daily0[lo + 1 : lo + 365])
    np.testing.assert_array_equal(journal.pop("clock"), np.arange(lo * 48 + 49, (lo + 365) * 48 + 1))
    assert set(journal) == {"shumdiag", "stempdiag"}
    end = str(1965 + 5 * ((year - 1961) // 5))
    fields = ("clock", "shumdiag", "stempdiag")
    folder = x / page / "physical"
    run = sealed(folder, base["physical"][1])["runs"]["labels"]
    key = "labels-" + end
    new = pack(folder / "labels" / (key + ".npz"), run["files"][key], fields)
    old_folder = native.parent / ("labels-01" if r["campaign"] else "labels-02")
    oldpin = sealed(old_folder, r["original"])["arms"]["base"][end]["report"]
    block = old_folder / "base" / end
    old = pack(block / "labels.npz", sealed(block, oldpin)["labels"], fields)
    start = lo % 1825
    reports = {}
    values = {}
    for mode, records in (("unified", new), ("legacy", old)):
        offset = slice(start + 1, start + 365)
        np.testing.assert_array_equal(records["clock"][offset], 48 * np.arange(lo + 2, lo + 366))
        values[mode] = {}
        count = 0
        for k, t in journal.items():
            v = values[mode][k] = records[k][offset].reshape(17472, 11)
            assert v.shape == t.shape
            assert np.max(abs(v - t)) == r["vs_native"][mode]["absolute"][k]
            count += int((abs(v - t) > 1e-8 + 1e-10 * abs(t)).sum())
        assert count == r["vs_native"][mode]["beyond"]
        reports[mode] = count
    events = []
    fields_checked = {}
    for k in ("stempdiag", "shumdiag"):
        a, b, t = values["legacy"][k], values["unified"][k], journal[k]
        limit = 1e-8 + 1e-10 * np.abs(t)
        before = abs(a - t) > limit
        after = abs(b - t) > limit
        mutual = abs(a - b) > 1e-8 + 1e-10 * abs(a)

        def counts(subset):
            return dict(
                n=int(subset.sum()),
                both_pass=int((subset & ~before & ~after).sum()),
                legacy_only=int((subset & before & ~after).sum()),
                unified_only=int((subset & after & ~before).sum()),
                both_fail=int((subset & after & before).sum()),
            )

        fields_checked[k] = dict(window=counts(np.ones_like(mutual)), located=counts(mutual))
        for i, j in np.argwhere(abs(b - a) > 1e-8 + 1e-10 * abs(a)):
            eps = 1e-8 + 1e-10 * abs(t[i, j])
            events.append(
                dict(
                    name=k,
                    day=2 + i // 48,
                    clock=lo * 48 + 49 + i,
                    layer=1 + j,
                    native=t[i, j],
                    unified=b[i, j],
                    legacy=a[i, j],
                    legacy_excess=abs(a[i, j] - t[i, j]) > eps,
                    unified_excess=abs(b[i, j] - t[i, j]) > eps,
                )
            )
    assert events == r["events"]
    frozen = read(x / "target-events.json", EXTRAS["target-events.json"])[site]
    assert frozen["compat"] == r["comparison"][1] and frozen["station"] == r["station"][1]
    subset = [q for q in frozen["rows"] if q["year"] == year]
    assert len(events) == len(subset) > 0
    for q in subset:
        assert any(all(event[k] == v for k, v in q.items() if k != "year") for event in events)
    return dict(
        checked=2 * 17472 * 11,
        fields=fields_checked,
        excess=reports,
        vs_legacy=len(events),
        both_pass=sum(not q["unified_excess"] and not q["legacy_excess"] for q in events),
        unified_failed=sum(bool(q["unified_excess"]) for q in events),
        legacy_failed=sum(bool(q["legacy_excess"]) for q in events),
    )


def routing(x, rows, out):
    """Check the handoff decisions against their actual complete series and previous input identities."""
    previous = x.parent / "20261226-domain-replay"
    source = previous / "routes.tsv"
    assert digest(source) == "8094acffdd94896fed597d8562b6547c497ff31674b87befbb6bc4afe30b72f4"
    old = {r["site"]: r for r in csv.DictReader(source.read_text(encoding="utf8").splitlines(), delimiter="\t")}
    table = TABLE.with_name("UNIFIED_STATIONS.tsv")
    checked = {}
    for line in csv.DictReader(table.read_text(encoding="utf8").splitlines(), delimiter="\t"):
        site, name = line["site"], line["station_report"]
        assert site not in checked and site in out["consumers"]
        tag, pin, r = rows[name]
        assert line["report_sha256"] == pin and tag in {"station", "fallback"}
        assert line["input_sha256"] == r["inputs"] and line["reference_sha256"] == r["reference"]
        assert (line["first_year"], line["last_year"], line["arm"]) == ("1961", "2010", "base")
        assert line["engine"] == out["consumers"][site] == r["selected"]
        assert line["route_reason"] == ("|".join(e["reason"] for e in r["events"]) or "nominal_pair_passed")
        assert line["training_ready"] == line["legacy_teacher_replacement_qualified"] == "false"
        origin = old[site]
        archived = sealed(previous / origin["product"], origin["receipt"])
        assert r["identity"] == line["identity"] == archived["input_identity"]
        assert line["source"] == origin["batch"] and int(line["usda"]) == r["usda"]
        assert line["legacy_engine"] == archived["engine"] and line["legacy_reasons"] == (origin["reasons"] or "none")
        assert line["selected_sha256"] == r["selection"]
        path = x / name
        if tag == "station":
            path = path / "pair"
            assert float(line["daily_max_abs"]) == r["daily"]["max_abs"]
            assert line["invalid_years"] == line["zero_gpp_mismatch"] == "0"
            assert line["process_targets"] == "research_readback_1995_2010"
            report = sealed(path, r["pair"][1])
            for j, k in enumerate(("agb", "bgb")):
                assert float(line["year_end_" + k + "_max_abs"]) == report["max_abs_year_end"][j]
                assert float(line["annual_increment_" + k + "_max_abs"]) == report["growth"]["max_abs_increment"][j]
            source = sealed(path.parent / "physical", r["physical"][1])["runs"]["plain"]
            for k in ("thermal_steps", "hydro_steps"):
                assert int(line[k]) == sum(q["summary"][k] for q in source["years"].values())
        else:
            assert line["daily_max_abs"] == "NA" and line["process_targets"] == "unavailable"
        values = pack(path / "selected.npz", r["selection"])["days"]
        assert values[-1, 2:4].tolist() == [float(line[k + "_2010"]) for k in ("AGB", "BGB")]
        for k, w in (("derivative", "two_year_jvp"), ("heat", "subdaily_heat_check")):
            if site in out[k]:
                (check,) = [v for phase, _, v in rows.values() if phase == k and v["site"] == site]
                assert line[w] == ("pass" if check["passed"] else "fail")
            else:
                assert line[w] == "not_tested"
        checked[site] = line["engine"]
    assert checked == out["consumers"]
    return {site: result for site, result in checked.items() if result != old[site]["engine"]}


def verify(root):
    x = root / "outputs/research/compact-physics/20261226-unified"
    rows = read_manifest(x)
    panel = {}
    out = {
        k: {}
        for k in (
            "station",
            "default",
            "annual",
            "timing",
            "heat",
            "history",
            "compat",
            "derivative",
            "oldgrad",
            "response",
            "boundary",
            "capacity",
            "profiles",
            "fallback",
        )
    }
    for name, (stage, pin, r) in rows.items():
        if stage != "station":
            continue
        site = r["site"]
        assert site in PANEL and site not in panel
        panel[site] = station(root, x / name, r)
        out[stage][site] = dict(engine=r["selected"], max_abs=r["daily"]["max_abs"])
    assert set(panel) == PANEL
    for name, (stage, pin, r) in rows.items():
        site = r["site"]
        if stage in ("default", "fallback"):
            assert r["product"] == "nominal_daily_live_carbon" and not r["training_ready"]
            assert not r["legacy_teacher_replacement_qualified"]
            assert not r["subdaily_processes_qualified"] and not r["derivatives_qualified"]
        if stage == "compat":
            out[stage][site] = legacy_labels(root, x, rows, r)
        if stage == "profiles":
            key = site + "/" + str(r["through"])
            assert key not in out[stage]
            out[stage][key] = profiles(root, x, rows, x / name, r, panel[site][0])
        if stage == "capacity":
            out[stage][site] = check_capacity(x, rows, r)
        if stage == "boundary":
            out[stage][site + "/" + r["arm"]] = boundary(x, rows, x / name, r)
        if stage == "default":
            full, model = station(root, x / name, r)
            same(full, panel[site][0])
            same(model, panel[site][1])
            original = next(rr for tag, _, rr in rows.values() if tag == "station" and rr["site"] == site)
            for k in ("selection", "daily", "inputs", "reference", "identity", "selected", "instrumentation"):
                assert r[k] == original[k]
            a = sealed(x / name / "physical", r["physical"][1])
            baseline = next(x / n for n, (tag, _, rr) in rows.items() if tag == "station" and rr["site"] == site)
            b = sealed(baseline / "physical", original["physical"][1])
            for k in ("plain", "labels"):
                assert a["runs"][k]["files"] == b["runs"][k]["files"]
            out[stage][site] = r["selected"]
        if stage == "annual":
            out[stage][site] = observed(root, x, rows, x / name, r, panel[site][0])
        if stage == "heat":
            out[stage][site] = heat(x, x / name, r)
        if stage == "history":
            out[stage][site] = history(x, rows, x / name, r)
        if stage == "timing":
            assert r["legacy_unchanged"] and r["days"] == 365 and len(r["sequence"]) == 8
            for k in ("cpu_s", "wall_s"):
                a, b = (float(np.median([item[k] for item in r["samples"][m]["repeats"]])) for m in ("legacy", "phase"))
                assert b / a == r["cpu_ratio" if k == "cpu_s" else "ratio"]
            out[stage][site] = r["ratio"]
        if stage == "response":
            key = site + "/" + r["arm"]
            product = response(root, x, rows, x / name, r, panel[site])
            if key in out[stage]:
                assert out[stage][key] == product
            out[stage][key] = product
        if stage == "oldgrad":
            n, token = r["derivative"]
            assert rows[n][:2] == ("derivative", token)
            probe = rows[n][2]
            assert r["min_K"] > 274.15 and r["last_clock"] == 17520 and r["identity"] == probe["identity"]
            series = {}
            for mode, group in (("legacy", r["legacy"]), ("unified", probe)):
                assert group["prefix_days"][:3] == [7, 28, 365]
                series[mode] = scores = np.array(group["jvp"])[:, :3]
                for trial in group["probes"]:
                    fd = np.array(trial["difference"])[:, :3]
                    over = np.abs(scores - fd) > 1e-6 + 1e-4 * np.maximum(np.abs(scores), np.abs(fd))
                    result = r["summary"][mode][str(trial["step"])]
                    assert over.sum(axis=2).tolist() == result["misses"]
                    assert int(over.sum()) == result["gap"]["misses"]
            old, new = series["legacy"], series["unified"]
            cross = np.abs(old - new) > 1e-6 + 1e-4 * np.maximum(np.abs(old), np.abs(new))
            assert cross.sum(2).tolist() == r["derivative_comparison"]["misses"]
            out[stage][site] = dict(warm_passed=r["legacy"]["passed"], cross_misses=int(cross.sum()))
        if stage == "derivative":
            jvp = np.asarray(r["jvp"])
            assert jvp.shape == (4, 7, 6) and np.isfinite(jvp).all()
            assert all(v["flags_changed"] == 0 for v in r["primal"].values())
            assert [trial["step"] for trial in r["probes"]] == [1e-5, 1e-6]
            for trial in r["probes"]:
                fd = np.asarray(trial["difference"])
                scaled = np.abs(jvp - fd) / (1e-6 + 1e-4 * np.maximum(np.abs(jvp), np.abs(fd)))
                assert trial["gap"]["max_scaled"] == scaled.max() and trial["gap"]["misses"] == (scaled > 1).sum()
                assert trial["gap"]["ok"] == (scaled.max() <= 1)
            assert r["passed"] == any(trial["gap"]["ok"] for trial in r["probes"])
            out[stage][site] = r["passed"]
        if stage == "fallback":
            assert r["selected"] == "full_jax" and r["events"] and "physical" not in r
            selected = pack(x / name / "selected.npz", r["selection"])["days"]
            balanced(selected)
            native = native_folder(root, r)
            assert site not in panel and not (x / name / "physical").exists()
            deck = sealed(native, r["reference"])["paper"]["deck"]
            same(daily(native, dict(r, deck=dict(original=deck))), selected)
            out[stage][site] = [v["reason"] for v in r["events"]]
    assert set(out["station"]) == PANEL
    pilots = {"141.0-075.0", "249.0-113.0"}
    assert set(out["default"]) == pilots | {"021.0-111.0"}
    assert set(out["timing"]) == set(out["compat"]) == PANEL - {"249.0-113.0"}
    assert set(out["annual"]) == set(out["heat"]) == pilots
    assert set(out["oldgrad"]) == set(out["derivative"]) == pilots
    assert set(out["history"]) == {"249.0-113.0"}
    # Verify before/after controls on both the completed and interrupted paths.
    saved = {}
    for site, n in (("141.0-075.0", 216), ("249.0-113.0", 60)):
        key = f"response-{site}-vcmax25_plus-"
        current = rows[key + "02"][2]
        if key + "01" in rows:
            previous = rows[key + "01"][2]
            for k in ("response", "annual", "phase_states", "daily", "batch", "legacy"):
                assert previous[k] == current[k]
        else:
            (frozen,) = [
                q
                for q in csv.DictReader(TABLE.read_text(encoding="utf8").splitlines(), delimiter="\t")
                if q["name"] == key + "01"
            ]
            assert frozen["stage"] == "failed"
            previous = read(x / (key + "01") / "failure.json", frozen["sha256"])
            assert "OutOfDomain: icy_year_boundary" in previous["error"]
            assert current["events"][0]["details"]["year"] == previous["runs"]["plain"]["active"]
        for k in ("station", "arm", "identity", "parameters", "arjv", "segments", "inputs", "physics"):
            assert current[k] == previous[k]
        count = 0
        for mode, row in current["runs"].items():
            assert row["files"] == previous["runs"][mode]["files"]
            for name, pin in row["files"].items():
                assert digest(x / (key + "01") / "physical" / mode / (name + ".npz")) == pin
                count += 1
        assert count == n
        saved[site] = count
    out["response_controls"] = saved
    assert set(out["response"]) == {s + "/" + a for s in pilots for a in ("vcmax25_plus", "vcmax25_minus")}
    all_segments = [(n, pin) for n, (stage, pin, _) in rows.items() if stage == "native"]
    referenced = {(n, p) for stage, _, q in rows.values() if stage == "response" for n, p in q["segments"]}
    assert len(all_segments) == 40 and set(all_segments) == referenced
    assert set(out["boundary"]) == {"249.0-113.0/vcmax25_plus"}
    assert set(out["capacity"]) == {"249.0-113.0"}
    assert {n for n in out["profiles"]} == {
        *(f"101.0-117.0/{year}" for year in (1967, 1970, 1973, 1975, 1978)),
        "221.0-089.0/1963",
        "221.0-089.0/2001",
    }
    assert sum(d["vs_legacy"] for d in out["profiles"].values()) == 58
    for site in ("101.0-117.0", "221.0-089.0"):
        assert (
            sum(v["vs_legacy"] for k, v in out["profiles"].items() if k.startswith(site + "/"))
            == out["compat"][site]["target_excess"]
        )
    extra_controls(x, rows, out)
    out["changed_engine"] = routing(x, rows, out)
    assert out["changed_engine"] == {"249.0-113.0": "compact"}
    return out


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
