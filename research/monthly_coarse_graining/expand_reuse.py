"""D6/D3 reuse gate. Only two training sites and two actually matching parameter vectors."""

import csv
import json
import subprocess

import numpy as np

from . import compact_package as pkg
from . import expand_plan as plan
from . import multisoil_common as common
from . import multisoil_control as control
from . import multisoil_labels as labels
from . import teacher50_run as blocks
from . import teacher50_store as store
from . import teacher_bulk as bulk
from .delivery_capture import sha, verify
from .fit_water import scripts

LEGACY = "6c41d88e3c59fcfe726ade82b1c7fea27b2b4e31"
COST = "f1605506f87e17fef95d60143da19024bed5dc5b2f4ab0892078dabffe61e66e"
OLD = {"base": "base", "vcmax25_minus": "vc90"}


def source_changes(source):
    """Verify historical source hashes, including the four pre-multisoil files."""
    current = scripts(source)
    diff = {}
    for name, old in source.items():
        if current[name] == old:
            continue
        relative = f"research/monthly_coarse_graining/{name}.py"
        blob = subprocess.check_output(["git", "show", LEGACY + ":" + relative])
        verify(sha(blob) == old, "unidentified legacy source " + name)
        diff[name] = dict(legacy=old, current=current[name])
    return diff


def legacy(root, site):
    verify(common.PLAN == plan.PROTOCOL and common.scope(site) == 2, "two old training sites only")
    raw = (common.HERE / "TEACHER_BULK_COST.tsv").read_bytes()
    verify(sha(raw) == COST, "old publication digest")
    table = csv.DictReader(raw.decode().splitlines(), delimiter="\t")
    pins = {r["stage"]: r["digest"] for r in table if r["site"] == site and r["status"] == "passed"}
    path = bulk.station(root, site)
    records, changed = {}, {}
    for stage in ("input", "base", "accept"):
        r, _ = store.sealed(path / (stage + "-01"), pins[stage])
        verify(
            r["site"] == site
            and r["stage"] == stage
            and r["git"] == LEGACY
            and r["contract"] == bulk.contract()
            and r["physics"] == common.native.PHYSICS
            and r["runtime"]["source_sha256"] == store.PACKAGE
            and r["runtime"]["x64"]
            and r["backend"] == "cpu"
            and r["precision"] == "float64",
            "legacy station or implementation",
        )
        records[stage] = r
        changed[stage] = source_changes(r["source"])
    a, b = records["accept"], records["base"]
    verify(
        b["inputs"] == a["inputs"] == pins["input"]
        and a["attempt"] == pins["base"]
        and b["physical"] == a["physical"] == pins["physical"]
        and b["arjv"] == a["arjv"] == records["input"]["paper"]["arjv"]
        and b["runtime"] == a["runtime"] == records["input"]["runtime"],
        "old source chain",
    )
    return path, pins, records, changed


def weather(old_path, current_path, old, new):
    for name in (
        "runtime",
        "backend",
        "physics",
        "platform",
        "env",
        "files",
        "initial_clock",
        "forcing_indices",
        "seed_gC",
        "effective",
        "date0",
        "years",
    ):
        verify(old[name] == new[name], "legacy forcing mismatch: " + name)
    verify(all(old["paper"][k] == v for k, v in new["paper"].items()), "legacy deck or parameters")
    comparisons = {}

    def compare(name, ref, cur):
        comparisons[name] = control.delta(pkg.read_npz(old_path / name, ref), pkg.read_npz(current_path / name, cur))

    compare("initial.npz", old["initial"], new["initial"])
    for end in map(str, store.ENDS):
        for kind in ("raw", "half"):
            compare(f"{kind}-{end}.npz", old["blocks"][end][kind], new["blocks"][end][kind])
    return control.summary(comparisons)


def match(path, old, folder, current, arm):
    key = OLD[arm]
    link = old["accept"]["arms"][key]["link"]
    params = old["input"]["paper"]["parameter_readback"]
    verify(
        link["arm"] == key
        and link["site"] == current["site"]
        and link["inputs"] == old["base"]["inputs"]
        and link["contract"] == bulk.contract()
        and link["design"] == old["base"]["design"]
        and link["code"] == sha(json.dumps(old["base"]["source"], sort_keys=True).encode())
        and link["axes"] == list(bulk.AXES)
        and tuple(link["scales"]) == labels.ARMS[arm],
        "unmatched parameter arm",
    )
    np.testing.assert_array_equal(link["params"], np.asarray(params) * labels.ARMS[arm])
    previous = link["inputs"]
    changes = {}
    for end, meta, data, final, first in labels.read(folder, current, params, arm):
        k = str(end)
        expected = old["accept"]["arms"][key]["blocks"][k]
        verify(expected == old["base"]["arms"][key][k]["report"], "archived block digest")
        previous, ref, state, one = blocks.read_block(
            path / "base-blocks" / key / k, blocks.header(link, end, previous), expected=expected
        )
        verify(link["params"] == meta["link"]["params"], "actual parameters")
        changes[k] = control.delta(ref, data)
        changes["end-" + k] = control.delta(pkg.flatten(dict(column=state)), pkg.flatten(dict(column=final)))
        if first is not None:
            changes["day1"] = control.delta(pkg.flatten(dict(column=one)), pkg.flatten(dict(column=first)))
    verify(len(changes) == 21, "incomplete archived arm")
    return dict(legacy=key, **control.summary(changes))


def compare(root, site, src, report, folder, teacher):
    path, pins, old, changes = legacy(root, site)
    inputs = weather(path / "input-01", src, old["input"], report)
    data = {arm: match(path, old, folder, teacher, arm) for arm in OLD if arm in teacher["arms"]}
    exact = [arm for arm, row in data.items() if inputs["bits_different"] == row["bits_different"] == 0]
    return dict(
        publication=COST,
        git=LEGACY,
        pins=pins,
        source_changes=changes,
        inputs=inputs,
        matches=data,
        bitwise_equal=exact,
        other_legacy_arms_not_substituted=["vc110", "slow_minus", "slow_plus"],
    )
