"""Generate six-year original-physics labels for a frozen confirmation panel."""

import argparse
import json
import os
import sys
import threading
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import compact_package as package
from . import compact_run
from . import daily_labels as native
from . import panel_labels as panel
from .compact_run import audit, execute, read_case
from .compact_sites import file_sha
from .daily_fit import labels
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

NAMES = ("base", "mix1", "mix2", "mix3", "mix4")
LIMIT_MIB = 2.5 * 1024
SOURCE_NAMES = tuple(
    dict.fromkeys(
        package.SOURCES
        + (
            "compact_run",
            "compact_sites",
            "archive_panel",
            "daily_labels",
            "daily_fit",
            "panel_labels",
            "confirm_protocol",
            "confirm_inputs",
            "confirm_labels",
        )
    )
)


def contract(panel_path):
    """Check the entire input completion receipt before any label work."""
    from . import confirm_inputs, confirm_protocol

    plan, selection = confirm_protocol.read(panel_path)
    order = plan["groups"]["confirm"]
    verify(len(order) == 16 and len(set(order)) == 16, "confirmation cohort")
    verify([x["site"] for x in plan["sites"]] == order, "confirmation site order")
    verify(all(x["group"] == "confirm" for x in plan["sites"]), "confirmation group")
    raw = (panel_path / "inputs.json").read_bytes()
    complete = json.loads((panel_path / "inputs-complete.json").read_bytes())
    verify(complete["run"] == sha(raw), "unfinished or changed input inventory")
    inventory = json.loads(raw)
    verify(inventory["selection"] == selection and list(inventory["receipts"]) == order, "input selection and order")
    verify(
        inventory["complete"] is True and inventory["source"] == scripts(confirm_inputs.SOURCES),
        "input completion or source",
    )
    startup_path = panel_path / "inputs-start.json"
    verify(file_sha(startup_path) == inventory["startup"], "input startup receipt")
    start = json.loads(startup_path.read_bytes())
    verify(
        start["selection"] == selection
        and start["physics"] == plan["physics"]
        and start["source"] == inventory["source"],
        "input startup provenance",
    )
    verify(
        file_sha(panel_path / "receipts" / "forcing.json") == inventory["forcing"] == start["forcing"],
        "input forcing receipt",
    )
    if inventory["control"] is not None:
        control_path = panel_path / "receipts" / "public-control.json"
        verify(file_sha(control_path) == inventory["control"], "input public control")
        control = json.loads(control_path.read_bytes())
        verify(control["exact"] and control["site"] in order, "input zero-change control")
    cases = {}
    for frozen in plan["sites"]:
        site = frozen["site"]
        multipliers(plan, site)
        receipt = panel.admission(panel_path, site, "confirm", selection)
        verify(receipt is not None and receipt[1] == inventory["receipts"][site], "input terminal receipt")
        checked = confirm_inputs.checked_case(panel_path, frozen, selection, start)
        verify(
            checked == receipt
            and inventory["records"][site]["digest"] == receipt[1]
            and inventory["records"][site]["status"] == receipt[0]["status"],
            "input full readback",
        )
        cases[site] = receipt
    admitted = [site for site in order if cases[site][0]["status"] == "admitted"]
    verify(not admitted or inventory["control"] is not None, "missing input zero-change control")
    if admitted:
        verify(
            control["site"] in admitted and cases[control["site"]][0]["public_control_sha256"] == inventory["control"],
            "public control receipt",
        )
    return plan, selection, sha(raw), cases


def multipliers(plan, site):
    arms = plan["trials"][site]["multipliers"]
    verify(list(arms) == list(NAMES), "confirmation arm order")
    for name, values in arms.items():
        q = np.asarray(values, dtype=np.float64)
        verify(q.shape == (4,) and np.isfinite(q).all() and np.all(q > 0), "four positive multipliers")
        if name == "base":
            np.testing.assert_array_equal(q, np.ones(4))
    return arms


def peak(proc):
    value = proc.memory_info().peak_wset / 2**20
    verify(value < LIMIT_MIB, "2.5 GiB peak working-set cap")
    return value


def watchdog(proc):
    stop = threading.Event()

    def watch():
        while not stop.wait(0.2):
            if proc.memory_info().peak_wset >= LIMIT_MIB * 2**20:
                print("physical label worker exceeded 2.5 GiB working-set cap", file=sys.stderr, flush=True)
                os._exit(70)

    threading.Thread(target=watch, daemon=True).start()
    return stop


def verify_checkout(args, plan):
    from .confirm_inputs import worktree_identity

    ident = worktree_identity()
    verify(Path(args.root).resolve() == Path(plan["root"]).resolve(), "confirmation source root")
    verify(ident["physics"] == plan["physics"], "confirmation physical source")


def ordinary_control(args, case, folder):
    """Run the public non-trace physical path once, or reuse its completed receipt."""
    control = folder / "control"
    if not (control / "run.json").exists():
        verify(not control.exists(), "interrupted ordinary control requires inspection")
        control_args = SimpleNamespace(
            root=args.root,
            cache=args.cache,
            cpu=args.cpu,
            case=Path(case["case"]),
            learned=False,
            scale=[1.0] * 4,
            resume=None,
            days=panel.DAYS,
            repeats=1,
            output=control,
        )
        compact_run.run(control_args)
    return control


def label_site(args, ident, proc, compiler, case, admission_sha, selection, arms, source, require_control):
    import jax

    start, cpu = perf_counter(), process_time()
    site = case["site"]
    folder = args.panel / "labels" / site
    folder.mkdir(parents=True, exist_ok=True)
    run_args = SimpleNamespace(root=args.root, cache=args.cache, cpu=args.cpu, case=Path(case["case"]), learned=False)
    record = identity(run_args)
    raw, met = read_case(run_args, ident, record)
    static, state, params, days = panel.checked_input(raw, record, case)
    verify([x["year"] for x in met["years"]] == list(range(1963, 1969)), "forcing years")
    expected = panel.metadata(record, selection, "confirm", admission_sha, NAMES)
    expected["caller"] = scripts(("confirm_labels",))
    expected["multipliers"] = arms
    expected["confirmation_source"] = source
    record = panel.resume(folder, expected, NAMES, days)
    verify(record["multipliers"] == arms and record["confirmation_source"] == source, "resume confirmation contract")
    control = ordinary_control(args, case, folder) if require_control and "base" not in record["arms"] else None
    values = jax.block_until_ready(jax.device_put((static, state, params, days)))
    for name in NAMES:
        restored = panel.restore_pending(folder, record, name)
        if name in record["arms"]:
            if restored:
                labels(folder, record["origin"], name, days)
            arm = record["arms"][name]
            np.testing.assert_array_equal(arm["multipliers"], arms[name])
            np.testing.assert_array_equal(arm["parameters"], np.asarray(params) * np.asarray(arms[name]))
            continue
        exe, build = compiler.get(values)
        record["build"] = build
        actual = np.asarray(params) * np.asarray(arms[name])
        verify(actual[2] <= 0.8, "ALLOC_MIN outside supported range")
        actual_device = jax.device_put(actual)
        (end, (daily, detail)), timing = execute(exe, values[0], values[1], actual_device, values[3])
        end, daily, detail = jax.device_get((end, daily, detail))
        fields = package.flatten(daily)
        metrics = audit(fields, state, end, 0, met["years"][0]["year"])
        verify(not (fields.keys() & detail.keys()), "label key collision")
        fields.update(detail)
        checks = native.validate(fields, days.end_clock, state)
        if name == "base" and require_control:
            checks["readout_control"] = native.compare_base(control, record, fields)
        arm = dict(multipliers=arms[name], parameters=actual.tolist(), build=build, timing=timing, **metrics, **checks)
        record.update(peak_mib=peak(proc), cpu_s=process_time() - cpu, wall_s=perf_counter() - start)
        panel.commit_arm(folder, record, name, fields, arm)
        readback, loaded = labels(folder, record["origin"], name, days)
        verify(loaded["daily"] == record["arms"][name]["sha"], "public label readback")
        del end, daily, detail, fields, readback
        print(site, name, "verified", record["peak_mib"], flush=True)
    verify(tuple(record["arms"]) == NAMES, "complete physical arms")
    result = dict(
        status="admitted",
        case=case["case_sha256"],
        run=file_sha(folder / "run.json"),
        arms={name: record["arms"][name]["sha"] for name in NAMES},
        days=panel.DAYS,
        label_bytes=sum((folder / (name + ".npz")).stat().st_size for name in NAMES),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=peak(proc),
    )
    if "readout_control" in record["arms"]["base"]:
        result["control"] = record["arms"]["base"]["readout_control"]
    return result


def validate_site(panel_path, plan, selection, source, site, case, case_sha, row):
    verify(row["site"] == site and row["case_receipt"] == case_sha, "label site identity")
    verify(row["status"] in ("admitted", "failed", "excluded"), "label terminal status")
    if case["status"] != "admitted":
        verify(
            row["status"] == case["status"] and row["reason"] == case["reason"] and not row["arms"],
            "input failure changed",
        )
        return
    verify(row["case"] == case["case_sha256"], "label case identity")
    if row["status"] != "admitted":
        verify(row["status"] == "failed" and bool(row["reason"]), "physical failure reason")
        if "run" not in row:
            verify(not row["arms"], "unproven partial arms")
            return
    folder = panel_path / "labels" / site
    raw = (folder / "run.json").read_bytes()
    verify(sha(raw) == row["run"], "label run identity")
    if row["status"] == "admitted":
        verify(row["days"] == panel.DAYS, "label length")
    meta = json.loads(raw)
    verify(meta["format"] == 1 and meta["days"] == panel.DAYS, "label format")
    verify(meta["origin"]["case"] == row["case"] and meta["origin"]["mode"] == "control", "label origin")
    verify(
        meta["origin"]["initial"] == case["initial_sha256"]
        and meta["origin"]["weather"] == case["weather_sha256"]
        and meta["origin"]["forcing"] == case["atmosphere_sha256"],
        "label input provenance",
    )
    verify(
        meta["origin"]["bundle"]["site_code"] == site and meta["origin"]["bundle"]["panel_selection"] == selection,
        "label bundle identity",
    )
    case_meta = json.loads((panel_path / "cases" / site / "case.json").read_bytes())
    verify(meta["origin"]["bundle"] == case_meta["bundle"], "label bundle changed")
    verify(
        meta["source"] == scripts(package.SOURCES + ("compact_run",)) and meta["script"] == scripts(("daily_labels",)),
        "physical label sources",
    )
    verify(
        meta["caller"] == scripts(("confirm_labels",)) and meta["confirmation_source"] == source,
        "confirmation label sources",
    )
    verify(
        meta["panel"] == dict(selection=selection, group="confirm", admission=case_sha, arms=list(NAMES)),
        "label panel provenance",
    )
    arms = multipliers(plan, site)
    expected_names = list(NAMES) if row["status"] == "admitted" else list(NAMES[: len(row["arms"])])
    verify(
        meta["multipliers"] == arms and list(meta["arms"]) == expected_names and list(row["arms"]) == expected_names,
        "label arm plan",
    )
    params = np.asarray(case["checks"]["parameters"])
    for name in expected_names:
        item = meta["arms"][name]
        verify(item["sha"] == row["arms"][name] and item["multipliers"] == arms[name], "label arm identity")
        np.testing.assert_array_equal(item["parameters"], params * np.asarray(arms[name]))
    base = meta["arms"].get("base", {})
    if "readout_control" in base:
        verify(row.get("control") == base["readout_control"], "trace control identity")
        verify(file_sha(folder / "control" / "run.json") == row["control"]["report"], "trace control report")
    else:
        verify("control" not in row, "unexpected trace control")


def roster(panel_path):
    """Return verified terminal inventory and SHA; callers recheck each NPZ."""
    panel_path = Path(panel_path)
    plan, selection, inputs_sha, cases = contract(panel_path)
    raw = (panel_path / "labels.json").read_bytes()
    complete = json.loads((panel_path / "labels-complete.json").read_bytes())
    verify(complete["run"] == sha(raw), "unfinished label inventory")
    result = json.loads(raw)
    source = scripts(SOURCE_NAMES)
    verify(
        result["selection"] == selection and result["inputs"] == inputs_sha and result["source"] == source,
        "label inventory provenance",
    )
    verify(list(result["sites"]) == plan["groups"]["confirm"], "label inventory site order")
    for site, row in result["sites"].items():
        case, case_sha = cases[site]
        validate_site(panel_path, plan, selection, source, site, case, case_sha, row)
    controls = [site for site, row in result["sites"].items() if "control" in row]
    completed_base = [site for site, row in result["sites"].items() if "base" in row["arms"]]
    verify(
        len(controls) <= 1 and (not completed_base or controls == completed_base[:1]),
        "first successful base requires trace control",
    )
    verify(result["control_site"] == (controls[0] if controls else None), "trace control site")
    return result, sha(raw)


def run(args):
    verify(
        args.cpu == 10
        and all(
            os.getenv(k) == "1" for k in ("PJRT_NPROC", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        ),
        "CPU10 single-thread environment",
    )
    proc, ident = runtime(args)
    stop = watchdog(proc)
    try:
        plan, selection, inputs_sha, cases = contract(args.panel)
        verify_checkout(args, plan)
        source = scripts(SOURCE_NAMES)
        target = args.panel / "labels.json"
        complete = args.panel / "labels-complete.json"
        if complete.exists():
            roster(args.panel)
            print("confirmation labels already complete", flush=True)
            return
        receipts = args.panel / "confirm-label-receipts"
        receipts.mkdir(parents=True, exist_ok=True)
        compiler = panel.Compiler()
        rows = {}
        control_site = None
        for site in plan["groups"]["confirm"]:
            case, case_sha = cases[site]
            path = receipts / (site + ".json")
            if path.exists():
                row = json.loads(path.read_bytes())
                validate_site(args.panel, plan, selection, source, site, case, case_sha, row)
            else:
                row = dict(site=site, case_receipt=case_sha, arms={})
                if case["status"] != "admitted":
                    row.update(status=case["status"], reason=case["reason"])
                else:
                    row["case"] = case["case_sha256"]
                    start, cpu = perf_counter(), process_time()
                    try:
                        row.update(
                            label_site(
                                args,
                                ident,
                                proc,
                                compiler,
                                case,
                                case_sha,
                                selection,
                                multipliers(plan, site),
                                source,
                                control_site is None,
                            )
                        )
                    except Exception as exc:
                        row.update(
                            status="failed",
                            reason=f"{type(exc).__name__}: {exc}",
                            peak_mib=peak(proc),
                            cpu_s=process_time() - cpu,
                            wall_s=perf_counter() - start,
                        )
                        path_run = args.panel / "labels" / site / "run.json"
                        if path_run.exists():
                            meta = json.loads(path_run.read_bytes())
                            row.update(
                                run=file_sha(path_run), arms={name: arm["sha"] for name, arm in meta["arms"].items()}
                            )
                            if "readout_control" in meta["arms"].get("base", {}):
                                row["control"] = meta["arms"]["base"]["readout_control"]
                        validate_site(args.panel, plan, selection, source, site, case, case_sha, row)
                write(path, row)
            if "control" in row:
                verify(control_site is None, "multiple trace controls")
                control_site = site
            elif control_site is None:
                verify("base" not in row["arms"], "missing first successful base control")
            rows[site] = row
            print(site, row["status"], flush=True)
        verify(scripts(SOURCE_NAMES) == source, "sources changed during labeling")
        plan_now, selection_now, inputs_now, cases_now = contract(args.panel)
        verify(
            plan_now == plan and selection_now == selection and inputs_now == inputs_sha and cases_now == cases,
            "input contract changed during labeling",
        )
        for site, row in rows.items():
            case, case_sha = cases[site]
            validate_site(args.panel, plan, selection, source, site, case, case_sha, row)
        inventory = dict(selection=selection, inputs=inputs_sha, source=source, sites=rows, control_site=control_site)
        if target.exists():
            verify(json.loads(target.read_bytes()) == inventory, "unsealed label inventory differs from receipts")
        else:
            write(target, inventory)
        write(complete, dict(run=file_sha(target)))
        roster(args.panel)
    finally:
        stop.set()


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "cache"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    run(options())
