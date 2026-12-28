"""Verify isolated NAS restorations and publish compact, portable D10 receipts."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from . import forge_archive as archive
from . import forge_checkpoint as ck
from . import forge_pool as spec
from . import forge_runtime as runtime
from . import teacher50_store as store
from .delivery_capture import verify

TABLES = {
    "tables/fit": "FIT",
    "tables/coverage": "COVERAGE",
    "tables/speed": "SPEED",
    "tables/process": "PROCESS",
    "tables/precision": "PRECISION",
    "tables/precision_rollout": "PRECISION_ROLLOUT",
    "scores/metrics": "DEVELOPMENT",
}


def isolated(a):
    from . import joint_common, large_check, multisoil_net

    _, _, data, info = runtime.start(a, "forge_release", "forge_checkpoint", "forge_archive")
    home = a.root / spec.OUT
    verify(info["dataset"] == a.dataset, "wrong data")
    archived, _ = archive.catalog(home)
    site = "305.0-097.0"
    item = data["rows"][site]
    cache = "prefix/" + site + ".npz"
    copied = {}

    def restored(folder, k):
        incoming = folder / k
        verify(not incoming.samefile(home / k) and incoming.resolve() == incoming.absolute(), "isolated restore")
        verify([incoming.stat().st_size, spec.digest(incoming)] == archived[k], "different archive member")
        copied[k] = archived[k]
        return incoming

    short = spec.unpack(restored(a.prefix_root, cache), item["prefix"])
    original = large_check.prefix(spec.original(a.root, site, item), 2)
    tensors = {}
    for key in ("conditional", "joint"):
        tensors[key] = joint_common.fingerprint(multisoil_net.item(short, key))
        verify(tensors[key] == joint_common.fingerprint(multisoil_net.item(original, key)), "prefix changed")
    states = {}
    for arm in spec.ARMS:
        path = f"fit/{arm}/J"
        released, token = store.sealed(home / path)
        verify(released["config"]["dataset"] == a.dataset and not released["pilot"], "recovery source")
        index = len(released["config"]["order"])
        for name in ("run.json", "complete.json", "state.npz"):
            restored(a.fit_root, f"{path}/batch-{index:03}/{name}")
        d = a.fit_root / path
        r, pin = store.sealed(ck.folder(d, index), released["last"])
        state = ck.restore(d, r)
        value = joint_common.fingerprint(state)
        count = ck.adam_count(state[1])
        verify(
            value == joint_common.fingerprint(ck.restore(home / path, r)) and count == released["step"], "state changed"
        )
        states[arm] = dict(endpoint=token, terminal=pin, state=r["state"], tree=value, step=count)
    runtime.finish(info)
    dest = home / "recovery"
    dest.mkdir()
    print(store.seal(dest, dict(runtime=info, files=copied, tensors=tensors, states=states)))


def evidence(base, summary_pin, figures_pin):
    result, _ = store.sealed(base / "tables", summary_pin)
    charts, _ = store.sealed(base / "figures", figures_pin)
    back, pin = store.sealed(base / "recovery")
    schema, schema_pin = store.sealed(base / "schema")
    verify(schema["runtime"]["dataset"] == result["dataset"] and schema["site"] in spec.pool(), "schema origin")
    checks = dict(
        tables=summary_pin,
        figures=figures_pin,
        recovery=pin,
        schema=schema_pin,
        initial=result["initial"],
        data=result["dataset"],
        scores=result["score"]["receipt"],
        **result["checks"],
    )
    verify(
        charts["summary"] == summary_pin and result["protocol"] == spec.PROTOCOL and result["physics"] == spec.PHYSICS,
        "wrong release",
    )
    for k, v in charts["files"].items():
        verify(Path(k).name == k and spec.digest(base / "figures" / k) == v, "figure checksum")
    for k, token in checks.items():
        store.sealed(base / k, token)
    for arm in spec.ARMS:
        verify(back["states"][arm]["endpoint"] == result["fit"][arm + "-J"], "recovery lineage")
    return result, checks


def portable_copy(src, dst, token):
    """Quote an empty final TSV field so version control cannot strip its delimiter."""
    raw = src.read_bytes()
    verify(hashlib.sha256(raw).hexdigest() == token, "table input")
    git = raw.replace(b"\t\n", b'\t""\n')
    with dst.open("xb") as stream:
        stream.write(git)
    saved = dst.read_bytes()
    verify(saved == git, "table transfer")

    def read(data):
        return list(csv.reader(io.StringIO(data.decode("utf8"), newline=""), delimiter="\t", strict=True))

    verify(read(raw) == read(saved), "table fields changed")
    return spec.digest(dst)


def publish(a):
    base = (a.root / spec.OUT).resolve()
    result, pins = evidence(base, a.summary, a.figures)
    seen, shards = archive.catalog(base, verify_all=True)
    files = archive.select(base, [p.name for p in base.iterdir() if p.name != "archive"])
    verify(seen.keys() == files.keys(), "unarchived evidence")
    for k, path in files.items():
        verify(seen[k] == [path.stat().st_size, spec.digest(path)], "archive drift " + k)
    a.output.mkdir(parents=True)
    tables, original = {}, {}
    for key, alias in TABLES.items():
        folder, name = key.split("/")
        src = base / (key + ".tsv")
        token = (result if folder == "tables" else result["score"])["tables"][name]
        dst = a.output / ("FORGE_" + alias + ".tsv")
        tables[dst.name] = portable_copy(src, dst, token)
        original[dst.name] = token
    note = dict(
        campaign=spec.NAME,
        protocol=spec.PROTOCOL,
        teacher=spec.HISTORY,
        physics=spec.PHYSICS,
        split=spec.history()["split"],
        pins=pins,
        fit=result["fit"],
        tables=tables,
        original_tables=original,
        sources={p.name: spec.digest(p) for p in sorted(spec.HERE.glob("forge_*.py"))},
        archive=dict(
            entries=len(files),
            raw_bytes=sum(q[0] for q in seen.values()),
            zip_bytes=sum(x["bytes"] for x in shards.values()),
            shards={
                k: {n: v[n] for n in ("pin", "sha256", "entries", "bytes", "raw_bytes")} for k, v in shards.items()
            },
        ),
    )
    path = a.output / "FORGE_MANIFEST.json"
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(note, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(spec.digest(path), note["archive"]["entries"], note["archive"]["raw_bytes"], note["archive"]["zip_bytes"])


def check(folder):
    file = folder / "FORGE_MANIFEST.json"
    m = json.loads(file.read_bytes())
    verify(
        m["campaign"] == spec.NAME
        and m["physics"] == spec.PHYSICS
        and m["protocol"] == spec.PROTOCOL
        and m["teacher"] == spec.HISTORY
        and m["split"] == spec.history()["split"],
        "release scope",
    )
    verify(set(m["tables"]) == {"FORGE_" + s + ".tsv" for s in TABLES.values()}, "table set")
    verify(m["sources"] == {p.name: spec.digest(p) for p in sorted(spec.HERE.glob("forge_*.py"))}, "changed source")
    for k, token in m["tables"].items():
        verify(spec.digest(folder / k) == token, "changed table " + k)
    for a, b in (("entries", "entries"), ("raw_bytes", "raw_bytes"), ("bytes", "zip_bytes")):
        verify(sum(z[a] for z in m["archive"]["shards"].values()) == m["archive"][b], "archive totals")
    print("verified portable files", spec.digest(file))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    recovery = modes.add_parser("recovery", parents=[runtime.parser(__doc__)], add_help=False)
    recovery.add_argument("--dataset", required=True)
    recovery.add_argument("--prefix-root", type=Path, required=True)
    recovery.add_argument("--fit-root", type=Path, required=True)
    write = modes.add_parser("export")
    write.add_argument("--root", type=Path, required=True)
    write.add_argument("--output", type=Path, required=True)
    write.add_argument("--summary", required=True)
    write.add_argument("--figures", required=True)
    verify_only = modes.add_parser("check")
    verify_only.add_argument("--folder", type=Path, default=spec.HERE)
    args = p.parse_args()
    if args.mode == "recovery":
        isolated(args)
    elif args.mode == "export":
        publish(args)
    else:
        check(args.folder)
