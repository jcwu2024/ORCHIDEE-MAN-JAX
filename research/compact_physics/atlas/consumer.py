"""Test the frozen Hybrid reader with a disposable provider. Never create an index or a trainable teacher."""

import ast
import hashlib
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_filters as codec
from research.monthly_coarse_graining import multisoil_net as net
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import eco_handoff, evidence, experiment, phase_long, scope, unified
from . import forward, source

D9_CODE = {
    "atlas_data": "8b50b7d2be1f74fc648ea9ce8e0f8d2800314b8fc54df6c8f73b02f5c9e8843f",
    "joint_common": "7a505ef505ccca4291801429845e26f8bc91bcbc99af2cfa83a411c90002c5da",
}
D9_BASE = Path("outputs/research/monthly_coarse_graining")


def reader(db):
    """Load only the three reviewed definitions from the pinned local Git objects.

    Importing the campaign driver would rebuild a global split. Supply its already
    frozen training rows only. No plan changes, publication logic or fitting code.
    """
    ns = dict(
        hashlib=hashlib,
        np=np,
        cache=cache,
        net=net,
        pkg=pkg,
        store=store,
        verify=verify,
        meta=SimpleNamespace(BASE=D9_BASE, TREE=source.PHYSICS, D2="teacher50_e5c0e4eb", D3="teacher_bulk_f660541f"),
        plan=SimpleNamespace(SITES={s: int(r["njsc"]) for s, r in db.train.items()}, ROWS=db.train),
    )
    for module, names in [("joint_common", ["fingerprint"]), ("atlas_data", ["data", "batch"])]:
        key = source.D9 + ":research/monthly_coarse_graining/" + module + ".py"
        raw = subprocess.check_output(["git", "show", key], cwd=source.ROOT)
        verify(sha(raw) == D9_CODE[module], "unreviewed reader source")
        tree = ast.parse(raw, filename=key)
        tree.body = [d for d in tree.body if isinstance(d, ast.FunctionDef) and d.name in names]
        verify([d.name for d in tree.body] == names, "pinned reader definitions")
        exec(compile(tree, key, "exec"), ns)
        if module == "joint_common":
            ns["jc"] = SimpleNamespace(fingerprint=ns["fingerprint"])
    return ns["data"], ns["batch"]


def probe(path, case, station, physical, folder):
    """Exercise the two real packed shards only inside private TEMP."""
    w = case.weather
    s = case.site
    cache_dir = "readback"
    provider = "compact-physics-probe"
    dest = path / D9_BASE / provider / "sites" / s / cache_dir
    dest.mkdir(parents=True)
    mode = codec.FORMAT
    initial, drivers = cache.write_drivers(dest, case.paths["input"], w, mode)
    files = {}
    for first, last in cache.PERIODS:
        parts = []
        for year in range(first + 4, last + 1, 5):
            d = phase_long.read(folder / "labels", physical["runs"]["labels"], "labels-" + str(year))
            verify(len(d) == 54, "label source schema")
            parts.append({k: d[k] for k in cache.TARGETS})
        arrays = cache.join(parts)
        out = dest / f"base-{last}.npz"
        token = files[str(last)] = cache.write_fields(out, arrays, mode)
        check = cache.read_fields(out, token, mode)
        verify(not control.delta(arrays, check)["bits_different"], "packed targets changed")
        del arrays, parts, check
    report = dict(
        site=s,
        njsc=w["njsc"],
        inputs=case.pins["input"],
        physics=source.PHYSICS,
        paper=w["paper"],
        years=w["years"],
        initial=initial,
        drivers=drivers,
        format=mode,
        arms=dict(base=dict(files=files)),
        stage="temporary_consumer_check",
        training_ready=False,
        source_station=station,
    )
    pin = store.seal(dest, report)
    return dict(
        site=s,
        role="train",
        provider=provider,
        cache_dir=cache_dir,
        pins=dict(cache=pin, inputs=case.pins["input"]),
        origin=dict(deck=w["paper"]["deck"], parameters=w["paper"]["parameter_readback"]),
    )


def historical(db, case, data, batch, physical, folder):
    s = case.site
    if "index-01" not in db.rows[s]:
        return None
    status, pin = db.rows[s]["index-01"]
    verify(status == "closed" and s in scope.PANEL, "old control scope")
    r = store.sealed(db.site(s) / "index-01", pin)[0]
    verify(
        r["site"] == s
        and r["eligible"]
        and r["role"] == "train"
        and r["split"] == source.SPLIT
        and r["protocol"] == source.PLAN
        and r["physics"] == source.PHYSICS
        and r["category"] == "strict"
        and r["provider"] in ("expand_837c9fb5", "multisoil_631620da")
        and r["cache_dir"] in ("cache-01", "cache-04")
        and r["pins"]["inputs"] == case.pins["input"],
        "old D9 index identity",
    )
    ex = data(db.root, r)
    verify(batch(ex) == r["batch"], "old D9 readback")
    del ex
    # The actual joint input fingerprint covers consumed fields. Check all fifteen
    # stored groups as well, including intermediate clock labels.
    src = db.root / D9_BASE / r["provider"] / "sites" / s / r["cache_dir"]
    legacy = store.sealed(src, r["pins"]["cache"])[0]
    deltas = {}
    for first, last in cache.PERIODS:
        token = legacy["arms"]["base"]["files"][str(last)]
        fields = cache.read_fields(src / f"base-{last}.npz", token, legacy["format"])
        verify(set(fields) == set(cache.TARGETS), "wrong historical schema")
        for end in range(first + 4, last + 1, 5):
            chunk = phase_long.read(folder / "labels", physical["runs"]["labels"], "labels-" + str(end))
            i = (end - first - 4) * 365
            ref = {k: v[i : i + 1825] for k, v in fields.items()}
            deltas[str(end)] = control.delta(ref, {k: chunk[k] for k in ref})
        del fields, ref, chunk
    comparison = dict(**control.summary(deltas), blocks=deltas)
    return dict(index=pin, cache=r["pins"]["cache"], batch=r["batch"], provider=r["provider"], targets=comparison)


def run(args, record):
    db = source.Snapshot(args.root, record)
    s = args.case
    name, pin = args.candidate
    root = args.root / source.OUT / name
    verify(
        s in db.train
        and Path(name).name == name
        and root.resolve().parent == (args.root / source.OUT).resolve()
        and len(pin) == 64,
        "train-only station link",
    )
    _, r = unified._selection(root, pin)
    case = evidence.open_case(args.root, s)
    verify(
        r["selected"] == "compact"
        and r["reader_passed"]
        and r["site"] == s
        and not r["registered"]
        and r["identity"] == case.identity
        and r["inputs"] == case.pins["input"]
        and r["reference"] == case.pins["native"]
        and r["runtime"] == record["runtime"]
        and r["physics"] == record["physics"],
        "station not released for research readback",
    )
    folder = root / "physical"
    physical = store.sealed(folder, r["physical"][1])[0]
    verify(
        physical["sources"]["phase_scan.py"] == record["sources"]["phase_scan.py"]
        and physical["control"]["bits_different"] == 0,
        "wrong physical result",
    )
    data, batch = reader(db)
    old = historical(db, case, data, batch, physical, folder)
    start, days = case.inputs(2010)
    signed = forward.signed(folder, physical, start, days)
    verify(signed["passed"] and signed["days"] == 18250, "signed closure")
    del start, days
    direct = unified.example(args.root, root, pin, last=2010)
    expected = eco_handoff.fingerprint(direct)
    with tempfile.TemporaryDirectory(prefix="d9-readback-", dir=args.cache.parent) as temp:
        path = Path(temp)
        request = probe(path, case, pin, physical, folder)
        packed = data(path, request)
        observed = batch(packed)
        verify(observed == batch(direct) == expected["sha"], "different D9 batch")
        checks = cache.compare_batch(packed, direct)
        np.testing.assert_array_equal(packed.obs, unified.selected(root, pin).days[:, :6])
    verify(not path.exists(), "temporary files")
    record.update(
        site=s,
        identity=case.identity,
        inputs=case.pins["input"],
        station=args.candidate,
        reader=D9_CODE,
        targets=list(cache.TARGETS),
        format=codec.FORMAT,
        checks=checks,
        actual=expected,
        signed=signed,
        old=old,
        identical_to_old=observed == old["batch"] if old else None,
        diagnostic=True,
        consumer_only=True,
        d9_published=False,
        training_ready=False,
    )
    print(s, checks, observed, record["identical_to_old"])
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, cases=(*scope.PANEL, *scope.ATLAS), candidate=True)
