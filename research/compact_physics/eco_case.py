"""Pinned, local CPU-only diagnostic inputs. No roster discovery or teacher selection."""

import json

import jax
import numpy as np

from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import experiment, phase_grad, phase_window, transition

CASES = (phase_window.WARM, phase_window.COLD)
SPEC = experiment.HERE / "ECO_CASES.json"


def spec(site):
    raw = SPEC.read_bytes().replace(b"\r\n", b"\n")
    verify(sha(raw) == "24319feb31e1740cad6673156c7a04b0e371f8b69f99430b86d68b90dff42e61", "case definition")
    protocol = json.loads(raw)
    verify(site in CASES and protocol["params"] == list(compact_run.PARAMS), "unregistered direction")
    row = next(x for x in protocol["cases"] if x["site"] == site)
    return protocol, row


def prepare(args, record):
    protocol, row = spec(args.case)
    verify(
        record["physics"] == protocol["physics"]
        and record["runtime"] == protocol["runtime"]
        and record["campaign"] == protocol["campaign"],
        "wrong physics, runtime or provider",
    )
    for name, f in row["files"].items():
        verify(sha((args.root / f["path"]).read_bytes()) == f["sha256"], name)
    case, start, met = phase_window.prepare(args.root, args.case, record)
    verify(
        case.identity == row["identity"]
        and int(start["column"].clock) == protocol["initial_clock"]
        and case.weather["paper"]["arjv"] == row["fixed_arjv"]
        and not case.forcing()[0],
        "site, clock, ARJV or weather",
    )
    np.testing.assert_array_equal(row["params"], start["params"])
    record.update(
        diagnostic=True,
        registered=False,
        protocol=protocol["version"],
        files=row["files"],
        params=row["params"],
        fixed_arjv=row["fixed_arjv"],
        builds={},
        calls=[],
    )
    start = dict(
        site=start["site"], state=transition.warm_origin(start["column"]), seed=start["seed"], params=start["params"]
    )
    return protocol, row, case, start, met


def frozen(root, row):
    source = row["files"]["frozen"]
    old, _ = store.sealed((root / source["path"]).parent, source["sha256"])
    verify(not old["passed"] and old["prefix_days"] == list(phase_grad.PREFIXES), "unexpected baseline")
    return old


def execute(record):
    """Compile per shape/function once, block, and retain errors from the checked entry."""
    runs = {}

    def invoke(name, fn, label, *values):
        if name not in runs:
            runs[name], record["builds"][name] = compact_run.compile_checked(fn, *values)
            print("built", name, flush=True)
        out, timing = compact_run.execute(runs[name], *values)
        record["calls"].append(dict(name=name, label=label, **timing))
        return out

    return invoke


def gap(jvp, fd):
    jvp, fd = np.asarray(jvp), np.asarray(fd)
    verify(jvp.shape == fd.shape and np.isfinite(jvp).all() and np.isfinite(fd).all(), "derivatives")
    return abs(jvp - fd) / (1e-6 + 1e-4 * np.maximum(abs(jvp), abs(fd)))


def differences(minus, base, plus, h):
    """Keep left and right centred on the ordinary primal, independent of JVP rounding."""
    return (base - minus) / h, (plus - base) / h, (plus - minus) / (2 * h)


def zero(a, b):
    """Float64 bit comparisons, including sign of zero. Report primal drift separately."""
    a, b = np.asarray(a), np.asarray(b)
    verify(a.shape == b.shape and a.dtype == b.dtype == np.float64, "zero control")
    return dict(bits_changed=int(np.sum(a.view("u8") != b.view("u8"))), max_abs=float(abs(a - b).max()))


def device(*args):
    return jax.block_until_ready(jax.device_put(args))
