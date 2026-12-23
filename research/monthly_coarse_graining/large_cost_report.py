"""Read-only consolidation of the fixed D3 single-station cost receipts."""

import csv
import io
import json
from pathlib import Path

import numpy as np

from . import compact_package, compact_run, daily_inverse, large_check, large_cost, large_speed
from . import teacher50_data as pilot
from . import teacher50_store as store
from . import teacher_bulk as bulk
from .delivery_capture import sha, verify
from .fit_water import scripts

SITE = large_cost.SITE
ARCHITECTURES = tuple(large_cost.COUNTS)
KINDS = large_cost.KINDS
DAYS = dict(probe=730, conditional=12775, joint=12775, speed=18250)
STOCK_TOL = large_speed.TOL
IDENTITY = (
    "site",
    "stage",
    "command",
    "python",
    "module",
    "git",
    "physics",
    "platform",
    "cpu",
    "jax",
    "numpy",
    "optax",
    "precision",
    "backend",
    "runtime",
    "contract",
    "source",
    "env",
)
MACHINE = ("python", "module", "platform", "jax", "numpy", "optax", "precision", "backend", "runtime", "env")
NORMALIZATION = {
    "weather.offset": (13,),
    "weather.divisor": (13,),
    "humidity.offset": (),
    "humidity.divisor": (),
    "temperature.offset": (11,),
    "temperature.divisor": (11,),
}


def _same(a, b, label):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, err_msg=label)


def _finite(value, label, *, positive=False):
    a = np.asarray(value)
    verify(a.dtype.kind in "iuf" and np.isfinite(a).all(), label)
    if positive:
        verify(np.all(a > 0), label)


def _digest(value, label):
    verify(isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef"), label)


def _timing(row):
    _finite(row["wall_s"], "wall time", positive=True)
    _finite(row["cpu_s"], "CPU time")
    verify(row["cpu_s"] >= 0, "negative CPU time")


def _build(row):
    _timing(row["lower"])
    _timing(row["compile"])
    verify(type(row["temp_bytes"]) is int and row["temp_bytes"] >= 0, "XLA temporary memory")


def _pins(root):
    gate = large_cost.check_run(root)
    site = bulk.pilot()["sites"][SITE]
    folder = root / bulk.D2 / SITE
    accepted, digest = store.sealed(folder / "accept01", site["accept"])
    verify(
        accepted["site"] == SITE
        and accepted["stage"] == "accept"
        and accepted["inputs"] == site["inputs"]
        and accepted["contract"] == store.contract()
        and accepted["physics"] == store.native.PHYSICS
        and accepted["runtime"]["source_sha256"] == store.PACKAGE
        and accepted["precision"] == "float64"
        and accepted["backend"] == "cpu",
        "accepted D2 cost inputs",
    )
    train, index = store.sealed(folder / "accept01" / "train-1995", accepted["indexes"]["1995"])
    pilot.check_index(train, SITE, 1995)
    verify(train["inputs"] == site["inputs"], "unmatched training index")
    for arm, blocks in train["blocks"].items():
        verify(all(accepted["arms"][arm]["blocks"][k] == v for k, v in blocks.items()), "unmatched accepted block")
    inp, inputs = store.sealed(folder / "input01", site["inputs"])
    verify(
        inp["site"] == SITE
        and inp["stage"] == "input"
        and inp["initial_clock"] == 0
        and inp["contract"] == store.contract()
        and inp["paper"]["site"] == SITE
        and inp["physics"] == store.native.PHYSICS
        and inp["runtime"]["source_sha256"] == store.PACKAGE,
        "cold physical input receipt",
    )
    params = inp["paper"]["parameter_readback"]
    _finite(params, "nominal ecological parameters", positive=True)
    verify(len(params) == 4, "ecological parameters")
    return dict(
        protocol=large_cost.PROTOCOL,
        gate=large_cost.GATE,
        gate_report=gate,
        inputs=inputs,
        accept=digest,
        index=index,
        nominal_parameters=params,
        seed=large_cost.SEED,
        source_arms=list(bulk.BASE),
        weather_days=DAYS["joint"],
        contract=bulk.contract(),
        source=scripts(large_cost.SOURCES),
    )


def _command(row, root, folder):
    command = row["command"]
    verify(isinstance(command, list) and len(command) == 13 and Path(command[0]).name == "large_cost.py", "command")
    args = dict(zip(command[1::2], command[2::2], strict=True))
    verify(
        set(args) == {"--root", "--cache", "--cpu", "--stage", "--site", "--output"}
        and Path(args["--root"]).resolve() == root.resolve()
        and Path(args["--output"]).resolve() == folder.resolve()
        and args["--cpu"] == str(row["cpu"])
        and args["--stage"] == row["stage"]
        and args["--site"] == SITE,
        "unexpected cost invocation",
    )


def _process(row, folder, root, pins):
    verify(
        row["contract"] == pins["contract"]
        and row["source"] == pins["source"]
        and row["physics"] == store.native.PHYSICS
        and row["precision"] == "float64"
        and row["backend"] == row["runtime"]["backend"] == "cpu"
        and row["runtime"]["source_sha256"] == store.PACKAGE
        and row["runtime"]["x64"] is True
        and row["runtime"]["disable_jit"] is False
        and row["jax"] == row["runtime"]["packages"]["jax"]
        and row["numpy"] == row["runtime"]["packages"]["numpy"],
        "runtime identity",
    )
    verify(
        type(row["cpu"]) is int
        and row["cpu"] >= 0
        and Path(row["python"]).parent.name.upper() == "ORCJAX"
        and len(row["git"]) == 40
        and set(row["git"]) <= set("0123456789abcdef")
        and Path(row["module"]).resolve().parents[1] == bulk.HERE.parents[1].resolve(),
        "checkout and single CPU",
    )
    _command(row, root, folder)
    env = row["env"]
    verify(set(env) == set(compact_run.ENV), "thread environment identity")
    for key in ("JAX_ENABLE_X64", "PJRT_NPROC", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        verify(env[key] == "1", "single CPU double precision: " + key)
    verify(env["JAX_PLATFORMS"] == "cpu" and env["XLA_FLAGS"] == row["runtime"]["xla_flags"], "backend environment")
    snapshot = json.loads((folder / "inputs.json").read_bytes())
    verify(set(snapshot) == set(IDENTITY) and all(snapshot[key] == row[key] for key in IDENTITY), "process receipt")
    return {key: row[key] for key in MACHINE}


def _normalizer(norm):
    verify(set(norm) == set(NORMALIZATION), "normalizer keys")
    for key, shape in NORMALIZATION.items():
        verify(np.shape(norm[key]) == shape, "normalizer shape " + key)
        _finite(norm[key], "normalizer " + key, positive=key.endswith(".divisor"))
    encoded = json.dumps(norm, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha(encoded)


def _experiment(row, pins, arch, kind):
    verify(
        row["architecture"] == arch
        and row["kind"] == kind
        and row["retained_updates"] == 0
        and row["parameters"] == large_cost.COUNTS[arch]
        and all(
            row[key] == pins[key]
            for key in ("protocol", "gate", "inputs", "accept", "index", "seed", "source_arms", "weather_days")
        ),
        "cost experiment identity",
    )
    _timing(row["normalization"])
    return _normalizer(row["norm"])


def _loss(record, kind, key):
    parts, stats = record[key], record["stats"]
    verify(
        len(parts) == (10 if kind == "conditional" else 15) and len(stats) == (2 if kind == "conditional" else 9),
        "loss term dimensions",
    )
    _finite(parts, "loss terms")
    _finite(stats, "loss statistics")
    _finite(record["loss"], "loss")
    _finite(record["grad_norm"], "gradient norm", positive=True)
    _finite(record["update_norm"], "update norm", positive=True)
    expected = np.mean(parts) if kind == "conditional" else np.mean(parts[:5]) + np.mean(parts[5:])
    _same(record["loss"], expected, "original objective")
    if kind == "joint":
        verify(0 <= stats[7] < STOCK_TOL, "joint carbon ledger")


def _gradient_reference(folder, kind, reference, count):
    _digest(reference["gradient"], "gradient reference digest")
    sidecar = json.loads((folder / f"{kind}-reverse.json").read_bytes())
    verify(sidecar == reference, "reverse reference mismatch")
    data = compact_package.read_npz(folder / f"{kind}-grad.npz", reference["gradient"])
    verify(
        set(data) == set(map(str, range(len(data)))) and sum(a.size for a in data.values()) == count, "gradient weights"
    )
    for a in data.values():
        verify(a.dtype == np.float64 and np.isfinite(a).all(), "nonfinite or wrong precision gradient")
    norm = float(np.sqrt(sum(np.sum(a * a) for a in data.values())))
    _same(reference["norm"], norm, "saved native gradient norm")
    _finite(reference["loss"], "saved loss")
    _finite(reference["norm"], "saved gradient norm", positive=True)
    _build(reference["build"])
    _timing(reference["timing"])
    return dict(gradient=reference["gradient"], gradient_count=count, readback_norm=norm)


def _probe(folder, row, complete):
    checks, refs = row.get("checks", {}), row.get("references", {})
    verify(set(checks) <= set(refs) <= set(large_check.RATE), "training probe scope")
    if complete:
        verify(set(checks) == set(refs) == set(large_check.RATE), "incomplete two-year gradient check")
    result = {}
    for kind, ref in refs.items():
        files = (folder / f"{kind}-reverse.json", folder / f"{kind}-grad.npz")
        have_reference = all(path.is_file() for path in files)
        if not have_reference and not complete and kind not in checks:
            result[kind] = dict(complete=False, reference_complete=False)
            continue
        out = _gradient_reference(folder, kind, ref, row["parameters"])
        out["complete"] = kind in checks
        out["reference_complete"] = True
        if kind in checks:
            c = checks[kind]
            _loss(c, kind, "parts")
            verify(
                c["loss"] == ref["loss"]
                and c["grad_norm"] == ref["norm"]
                and c["reverse_build"] == ref["build"]
                and c["reverse"] == ref["timing"],
                "reference or native reverse result",
            )
            _finite(c["jvp"], "forward directional derivative")
            np.testing.assert_allclose(c["jvp"], c["grad_norm"], rtol=1e-7, atol=1e-9)
            _build(c["forward_build"])
            _timing(c["forward"])
            verify([f["h"] for f in c["fd"]] == [1e-4, 1e-6, 1e-8], "finite difference steps")
            for f in c["fd"]:
                _finite(f["slope"], "finite difference slope")
                _same(
                    f["relative_error"],
                    abs(f["slope"] - c["grad_norm"]) / c["grad_norm"],
                    "finite difference relative error",
                )
            out.update(
                grad_norm=c["grad_norm"],
                jvp=c["jvp"],
                fd_min_relative_error=min(f["relative_error"] for f in c["fd"]),
                fd_max_relative_error=max(f["relative_error"] for f in c["fd"]),
            )
        result[kind] = out
    return result


def _optimizer(row, kind, complete):
    opt = row.get("optimizer", {})
    if "put" in opt:
        _timing(opt["put"])
    if "build" in opt:
        _build(opt["build"])
    if "rate" in opt:
        verify(opt["rate"] == large_check.RATE[kind], "Adam rate")
        _finite(opt["available_bytes"], "available memory", positive=True)
    history = opt.get("history", [])
    verify([h["step"] for h in history] == list(range(1, len(history) + 1)) and len(history) <= 4, "update count")
    if complete:
        verify(len(history) == 4 and {"put", "build", "rate", "available_bytes"} <= set(opt), "incomplete updates")
        verify(opt["build"]["temp_bytes"] + 5 * 2**30 <= opt["available_bytes"], "memory admission")
    for h in history:
        _loss(h, kind, "terms")
        _timing(h)
        _timing(h["loss_grad"])
        verify(h["wall_s"] >= h["loss_grad"]["wall_s"] and h["cpu_s"] >= h["loss_grad"]["cpu_s"], "full update")
        _finite(h["peak_mib"], "update working set", positive=True)
    peaks = [h["peak_mib"] for h in history]
    verify(peaks == sorted(peaks), "process peak working set went backwards")
    if peaks:
        verify(max(peaks) <= row["peak_mib"], "process peak working set")
    summary = dict(
        updates=len(history),
        peak_mib=max(peaks) if peaks else None,
        temp_bytes=opt.get("build", {}).get("temp_bytes"),
        median_wall_s=None,
        median_cpu_s=None,
    )
    if len(history) == 4:
        for key in ("wall_s", "cpu_s"):
            median = float(np.median([h[key] for h in history[1:]]))
            summary["median_" + key] = median
            if complete or "median_" + key in opt:
                _same(opt["median_" + key], median, "hot update median")
    return summary


def _forward_diagnostics(diagnostic):
    days, clock = DAYS["speed"], DAYS["speed"] * 48
    verify(type(diagnostic["attempted_last_clock"]) is int, "forecast final attempted clock")
    prefix = diagnostic["carbon_valid_prefix_days"]
    verify(type(prefix) is int and 0 <= prefix <= days, "carbon valid prefix")
    verify(diagnostic["carbon_valid_prefix_last_clock"] == (48 * prefix if prefix else None), "prefix clock")
    neg = diagnostic["carbon_valid_prefix_negative_days"]
    verify(type(neg) is int and 0 <= neg <= prefix, "prefix negative GPP")
    invalid_clock = diagnostic["first_invalid_carbon_clock"]
    verify((type(invalid_clock) is int) if prefix < days else invalid_clock is None, "first invalid carbon clock")
    if diagnostic["last_clock"] is not None:
        verify(
            diagnostic["last_clock"] == diagnostic["attempted_last_clock"] == clock
            and prefix == days
            and diagnostic["negative_days"] == neg
            and diagnostic["first_invalid_carbon_clock"] is None,
            "accepted full forecast",
        )
        closure = diagnostic["closure"]
        verify(
            set(closure) == {"live_gC", "npp_gC", "reported_live_gC"}
            and all(0 <= x < STOCK_TOL for x in closure.values()),
            "forecast carbon closure",
        )
        verify(set(diagnostic["terminal"]) == {"AGB", "BGB"}, "terminal stocks")
        _finite(list(diagnostic["terminal"].values()), "terminal biomass")
        verify(all(v >= 0 for v in diagnostic["terminal"].values()), "negative terminal biomass")
    else:
        verify(diagnostic["negative_days"] is None and diagnostic["closure"] is None, "invalid forecast summary")


def _memory(row):
    verify(set(row) == {"rss_bytes", "peak_rss_bytes", "peak_private_bytes"}, "process memory fields")
    verify(type(row["rss_bytes"]) is int and row["rss_bytes"] > 0, "working set")
    for k in ("peak_rss_bytes", "peak_private_bytes"):
        verify(row[k] is None or (type(row[k]) is int and row[k] > 0), "peak process memory")
    verify(row["peak_rss_bytes"] is None or row["peak_rss_bytes"] >= row["rss_bytes"], "peak working set")


def _kernel(row, repeats, diagnostic):
    """Verify hot timing boundaries while preserving explicit failed or skipped calls."""
    if row["status"] == "skipped":
        verify(isinstance(row["reason"], str) and row["reason"], "skipped kernel without reason")
        return None
    verify(row["status"] in ("ok", "failed"), "kernel status")
    if row["build"] is not None:
        _build(row["build"])
    else:
        verify(row["status"] == "failed" and row["phase"] == "build", "missing compilation")
        _timing(row["build_failure"])
        _memory(row["memory"])
    calls = row["calls"]
    verify(len(calls) <= repeats, "too many hot calls")
    warm = row["warmup"]
    samples = ([warm] if warm is not None else []) + calls
    for call in samples:
        _timing(call)
        _memory(call["memory"])
        verify(call["status"] in ("ok", "failed"), "kernel call status")
        if "diagnostics" in call:
            diagnostic(call["diagnostics"])
        if call["status"] == "failed":
            verify(isinstance(call["error"], str) and call["error"], "failed call without evidence")
        else:
            verify("diagnostics" in call, "missing successful diagnostics")
    if row["status"] == "failed":
        verify(
            isinstance(row["error"], str) and row["error"] and row["phase"] in ("build", "warmup", "hot"),
            "failed kernel without evidence",
        )
        if row["phase"] == "build":
            verify(row["build"] is None and not samples, "unexpected failed-build calls")
        elif row["phase"] == "warmup":
            verify(
                warm is not None and warm["status"] == "failed" and warm["error"] == row["error"] and not calls,
                "warmup failure evidence",
            )
        else:
            verify(
                warm is not None
                and warm["status"] == "ok"
                and calls
                and calls[-1]["status"] == "failed"
                and calls[-1]["error"] == row["error"]
                and all(c["status"] == "ok" for c in calls[:-1]),
                "hot failure evidence",
            )
        return None
    verify(
        warm is not None and len(calls) == repeats and all(c["status"] == "ok" for c in samples),
        "incomplete hot timing",
    )
    verify(
        all(c["repeated_equal"] is True and c["diagnostics"] == warm["diagnostics"] for c in calls),
        "nonreproducible timing",
    )
    walls = [c["wall_s"] for c in calls]
    _same(row["median_s"], np.median(walls), "hot median")
    _same(row["median_cpu_s"], np.median([c["cpu_s"] for c in calls]), "hot CPU median")
    _same(row["min_s"], min(walls), "hot minimum")
    _same(row["max_s"], max(walls), "hot maximum")
    return warm["diagnostics"]


def _ad_diagnostics(d, count):
    verify(len(d["derivative"]) == count, "derivative shape")
    if d["value"] is None or any(v is None for v in d["derivative"]):
        verify(
            d.get("numerical_error") or all(v is None or np.isfinite(v) for v in d["derivative"]),
            "missing nonfinite derivative evidence",
        )
    else:
        _finite(d["value"], "projected value")
        _finite(d["derivative"], "projected derivative")


def _speed(row, pins, complete):
    speed = row.get("speed")
    if speed is None:
        verify(not complete, "missing 50-year speed record")
        return {}
    verify(
        speed["days"] == DAYS["speed"]
        and speed["years"] == 50
        and speed["repeats"] == 3
        and speed["cpu_affinity"] == [row["cpu"]]
        and speed["projection_length"] == 1300
        and speed["projection_channels"] == list(daily_inverse.CHANNELS)
        and speed["projection_scales"] == list(large_speed.SCALES)
        and speed["direction"] == list(large_speed.DIRECTION)
        and speed["parameter_axes"] == list(compact_run.PARAMS)
        and speed["parameters"] == pins["nominal_parameters"]
        and speed["execution"] == "full cold trajectory in annual checkpointed blocks",
        "fixed speed experiment",
    )
    _timing(speed["device_put"])
    _memory(speed["initial_memory"])
    _memory(speed["final_memory"])
    peak = speed["final_memory"]["peak_rss_bytes"]
    if peak is not None:
        verify(peak / 2**20 <= row["peak_mib"], "process peak working set")
    signed, strict = speed["signed"], speed["strict"]
    f = _kernel(signed["forward"], 3, _forward_diagnostics)
    t = _kernel(strict["forward"], 3, _forward_diagnostics)
    verify(
        strict["status"] == strict["forward"]["status"] and (t is None or t["last_clock"] == 48 * DAYS["speed"]),
        "strict status",
    )
    verify(f is None or f["last_clock"] == 48 * DAYS["speed"], "signed forward clock")
    if t is not None:
        verify(t["negative_days"] == 0, "strict entrance admitted negative daily GPP")

    if f is None:
        verify(
            signed["reverse"]["status"] == signed["jvp"]["status"] == "skipped", "derivatives of failed signed forecast"
        )
    else:
        verify(
            signed["reverse"]["status"] != "skipped" and signed["jvp"]["status"] != "skipped",
            "missing signed derivatives",
        )
    rev = _kernel(signed["reverse"], 3, lambda d: _ad_diagnostics(d, 4))
    tangent = _kernel(signed["jvp"], 1, lambda d: _ad_diagnostics(d, 1))
    if rev is not None:
        _finite(rev["derivative"], "finite reverse derivative")
        _finite(rev["value"], "reverse value")
    if tangent is not None:
        _finite(tangent["derivative"], "finite JVP")
        _finite(tangent["value"], "JVP value")
    if rev is not None and tangent is not None:
        verify(f is not None and "duality" in signed, "missing signed forecast or duality certificate")
        expected = large_speed._ad_check(
            signed["projected_value"],
            (rev["value"], rev["derivative"]),
            (tangent["value"], tangent["derivative"][0]),
            np.asarray(speed["direction"]),
            np.asarray(speed["parameters"]),
        )
        verify(set(expected) == set(signed["duality"]), "duality schema")
        for key, value in expected.items():
            if key == "passed":
                verify(signed["duality"][key] is value, "duality status")
            else:
                _same(signed["duality"][key], value, "duality " + key)
        expected_status = "ok" if expected["passed"] else "duality_failed"
    else:
        expected_status = "failed"
    verify(expected_status == signed["status"] == speed["status"], "signed speed status")
    if complete:
        verify(expected_status == "ok", "sealed failed signed forecast")
    return dict(
        signed_status=signed["status"],
        strict_status=strict["status"],
        signed_forward_s=signed["forward"]["median_s"],
        strict_forward_s=strict["forward"]["median_s"],
        reverse_s=signed["reverse"].get("median_s"),
        jvp_s=signed["jvp"].get("median_s"),
        negative_days=None if f is None else f["negative_days"],
        closure=None if f is None else f["closure"],
        strict_negative_days=None if t is None else t["negative_days"],
        strict_minus_signed_terminal=None
        if t is None or f is None
        else {key: t["terminal"][key] - f["terminal"][key] for key in ("AGB", "BGB")},
        strict_error=strict["forward"].get("error"),
        duality=signed.get("duality"),
    )


def _state(folder):
    marker = (folder / "complete.json").is_file()
    failure = (folder / "failure.json").is_file()
    verify(not (marker and failure), "ambiguous cost receipts: " + str(folder))
    if marker:
        return "ok"
    if failure:
        return "failed"
    return "incomplete" if folder.exists() else "missing"


def collect(root, *, require_complete=True):
    """Validate completed D3 cost attempts without opening any active stage."""
    root = Path(root)
    pins = _pins(root)
    site = bulk.station(root, SITE)
    report = dict(
        site=SITE,
        pins=pins,
        expected=16,
        completed=0,
        successful=0,
        failed=[],
        missing=[],
        incomplete=[],
        architectures={},
        normalization=None,
        machine=None,
    )
    probes = {}
    for arch in ARCHITECTURES:
        group = report["architectures"][arch] = dict(parameters=large_cost.COUNTS[arch], stages={})
        for kind in KINDS:
            stage = f"cost-{arch}-{kind}"
            folder = site / (stage + "-01")
            status = _state(folder)
            out = group["stages"][kind] = dict(status=status, folder=str(folder))
            if status in ("missing", "incomplete"):
                report[status].append(stage)
                continue
            report["completed"] += 1
            if status == "ok":
                row, digest = bulk.receipt(folder, stage, SITE, large_cost.SOURCES)
                report["successful"] += 1
                out["sealed"] = True
            else:
                raw = (folder / "failure.json").read_bytes()
                row, digest = json.loads(raw), sha(raw)
                verify(
                    row["site"] == SITE
                    and row["stage"] == stage
                    and all(isinstance(row.get(k), str) and row[k] for k in ("error", "error_type"))
                    and isinstance(row.get("reason"), str),
                    "invalid terminal failure",
                )
                report["failed"].append(stage)
                out["sealed"] = False
            out.update(receipt=digest, record=row)
            _timing(row)
            if "peak_mib" in row:
                _finite(row["peak_mib"], "process peak memory", positive=True)
            if status == "ok" or (all(key in row for key in IDENTITY) and (folder / "inputs.json").is_file()):
                machine = _process(row, folder, root, pins)
                if report["machine"] is None:
                    report["machine"] = machine
                verify(report["machine"] == machine, "changed timing machine or runtime")
                out["process_verified"] = True
            else:
                out["process_verified"] = False
            if status == "ok" or "norm" in row:
                norm = _experiment(row, pins, arch, kind)
                if report["normalization"] is None:
                    report["normalization"] = dict(sha256=norm, fields=row["norm"])
                verify(report["normalization"] == dict(sha256=norm, fields=row["norm"]), "changed normalization")
                out["normalization_sha256"] = norm
            if status == "ok" or "days" in row:
                verify(row["days"] == DAYS[kind], "incorrect cost horizon")
            if kind == "probe":
                if status == "ok" or "references" in row:
                    out["summary"] = _probe(folder, row, status == "ok")
                if status == "ok":
                    probes[arch] = digest
            else:
                if status == "ok" or "probe" in row:
                    verify(row["probe"] == probes.get(arch), "unmatched architecture probe")
                if kind in large_check.RATE:
                    out["summary"] = _optimizer(row, kind, status == "ok")
                else:
                    out["summary"] = _speed(row, pins, status == "ok")
    report["complete"] = report["completed"] == report["expected"]
    report["all_success"] = report["successful"] == report["expected"]
    if require_complete:
        verify(report["complete"], "unfinished cost stages: " + ", ".join(report["missing"] + report["incomplete"]))
    return report


def tsv(report):
    """One compact comparison row per architecture; blank means unavailable."""
    columns = (
        "architecture",
        "parameters",
        "probe",
        "conditional",
        "joint",
        "speed",
        "conditional_hot_s",
        "joint_hot_s",
        "conditional_peak_mib",
        "joint_peak_mib",
        "signed_status",
        "strict_status",
        "signed_forward_s",
        "strict_forward_s",
        "reverse_s",
        "jvp_s",
        "negative_days",
        "live_closure",
        "npp_closure",
        "duality_error",
    )
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    for arch, group in report["architectures"].items():
        stages = group["stages"]
        cond = stages["conditional"].get("summary", {})
        joint = stages["joint"].get("summary", {})
        speed = stages["speed"].get("summary", {})
        closure = speed.get("closure") or {}
        duality = speed.get("duality") or {}
        writer.writerow(
            [
                arch,
                group["parameters"],
                *(stages[k]["status"] for k in KINDS),
                cond.get("median_wall_s"),
                joint.get("median_wall_s"),
                cond.get("peak_mib"),
                joint.get("peak_mib"),
                speed.get("signed_status"),
                speed.get("strict_status"),
                speed.get("signed_forward_s"),
                speed.get("strict_forward_s"),
                speed.get("reverse_s"),
                speed.get("jvp_s"),
                speed.get("negative_days"),
                closure.get("live_gC"),
                closure.get("npp_gC"),
                duality.get("error"),
            ]
        )
    return stream.getvalue()
