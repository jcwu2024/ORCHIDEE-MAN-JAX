"""Build D17 indexes on a test node. Decode only permitted site records, no archive or target reads."""

import argparse
import gzip
import json
import re
import socket
from collections import Counter
from pathlib import Path

from . import split
from .split import require, sha

RT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
TAG = "hybrid-d17-20261231"
OUT = RT / "outputs/research" / TAG
TP = RT / "transfer" / TAG
ROOTS = {
    "a": (
        OUT.parent / "compact-d16-formal-20261230",
        "53efdd12b913ca6bb9057eccb174329e19af1d6d4f3f600e9e82e4231d504b4b",
    ),
    "b": (
        OUT.parent / "compact-d16-vault-20261230",
        "6bc0d9be972386e4fc565b6c56b0cc57eae3b1e81c32cf281d9364f4a216725e",
    ),
}
COLLECTORS = {
    "batch-01": ("17822307", "434e7735e79180e00ccba6d8b45344fe5e1a00be"),
    "batch-02": ("17829623", "90c70b57c9d8fafc4c26cdb8d07fbe2acf8470a4"),
}
BIND = dict(
    source_id="compact_df0319fd_d16_v1",
    physical="df0319fd1d2b5c2aee024cb2524e61e17925d4d5",
    compact_tree="dbba1e469003ce0d08787ce693238e7cfa7aef0b",
    jax_tree="6219279e75803ed1d36847771e56e18689a55001",
    production_sha256="ae77446289848694b960aa9a84760dd8f1148e14009e6750c48431c5088b5fdf",
    split_sha256="ae7700a79342ed311a32c71c27fafbcc5fd15dbc2e5b863c5ddac68636160aed",
    plan="7b7e3ad1e586d08baf504026badd7ab8a363e688c649774922c8051964b124ff",
)
YEARS = tuple(range(1961, 2011, 5))
FLAGS = ("cold", "freeze", "snow", "solid_input", "water_warning", "independent_restriction", "dry_review")


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def write(path, raw):
    with path.open("xb") as f:
        f.write(raw)
    require(sha(path.read_bytes()) == sha(raw), "write/readback")
    return sha(raw)


def authenticated(path, token, allowed):
    g = split.groups()
    require(allowed and set(allowed) <= set(g["train"] + g["validation"]), "outside release access")
    # Entire-file authentication but no decoding, statistics or export of withheld station rows.
    require(
        path.resolve(strict=True) == path and path.with_suffix(".sha256").read_text().strip() == token, "source seal"
    )
    raw = path.read_bytes()
    require(sha(raw) == token, "signed release")
    prefix, sep, payload = raw.partition(b'"sites":{')
    body, closing, suffix = payload.rpartition(b'},"source_id":')
    require(sep and closing, "producer layout")
    meta = json.loads(prefix + sep + closing + suffix)
    require(
        meta["kind"] == "production" and meta["fit_authorized"] is False and all(meta[k] == v for k, v in BIND.items()),
        "version or identity",
    )
    decoder = json.JSONDecoder()
    for site in sorted(allowed):
        marker = b'"' + site.encode("ascii") + b'":'
        offset = body.find(marker)
        if offset < 0:
            continue
        require(body.find(marker, offset + 1) < 0, "duplicate station")
        start = offset + len(marker)
        # Compact rows are canonical one-line JSON. Only decode this site's subobject.
        stop = body.find(b'},"', start)
        while stop >= 0 and re.match(rb'\d{3}\.0-\d{3}\.0":\{', body[stop + 3 : stop + 22]) is None:
            stop = body.find(b'},"', stop + 1)
        section = body[start:] if stop < 0 else body[start : stop + 1]
        row = decoder.decode(section.decode("ascii"))
        require(row["key"] == site and encode(row) == section, "signed station row")
        meta["sites"][site] = row
    return meta


def validate(site, item, archive, label):
    require(label in COLLECTORS and archive in ROOTS, "unregistered archive")
    job, code = COLLECTORS[label]
    require(
        item["key"] == site
        and item["source_id"] == BIND["source_id"]
        and item["physical"] == BIND["physical"]
        and item["job"] == job
        and item["code"] == code
        and item["path"] == f"{label}/shards/{site}.zip"
        and (item["role"] in ("train", "dev") if archive == "a" else item["role"] == "test")
        and item["kind"] == "production"
        and item["status"] == "complete"
        and item["technical"] is True
        and item["fit_authorized"] is False
        and item["independent_certified"] is False
        and [w["first"] for w in item["windows"]] == list(YEARS),
        "collector and scope",
    )
    prior = None
    for y, w in zip(YEARS, item["windows"], strict=True):
        require(
            w["last"] == y + 4
            and w["prefix"] == f"{y}/"
            and w["before"] == (y - 1961) * 17520
            and w["after"] == w["before"] + 87600
            and w["technical"] is True
            and w["fit_authorized"] is False
            and w["role"] == item["role"]
            and w["njsc"] == item["njsc"]
            and set(w["flags"]) == set(FLAGS)
            and len(w["params"]) == 4,
            "window",
        )
        if prior is not None:
            require(prior["end"] == w["start"] and prior["params"] == w["params"], "broken restart or parameters")
        prior = w


def collect(allowed):
    live = set(split.groups()["train"] + split.groups()["validation"])
    require(allowed and allowed <= live, "unassigned or held-out site")
    out = {}
    for archive, (base, seal) in ROOTS.items():
        index = authenticated(base / "batch-02/combined.json", seal, allowed)
        require(
            index["root"] == str(base)
            and not index["missing"]
            and [r["label"] for r in index["attempts"]] == list(COLLECTORS),
            "joint publication",
        )
        for attempt in index["attempts"]:
            label = attempt["label"]
            part = authenticated(base / label / "index.json", attempt["index_sha256"], allowed)
            require(
                part["label"] == label
                and part["root"] == str(base)
                and (part["job"], part["code"]) == COLLECTORS[label] == (attempt["job"], attempt["code"]),
                "batch lineage",
            )
            for s, v in part["sites"].items():
                require(s in allowed and s not in out and index["sites"].get(s) == v, "cross-archive collision")
                validate(s, v, archive, label)
                path = base / v["path"]
                require(
                    path.resolve(strict=True) == path and path.stat().st_size == v["bytes"],
                    "shard missing or wrong length",
                )
                out[s] = dict(archive=archive, batch=label, part_sha=attempt["index_sha256"], row=v)
        require(index["sites"].keys() == {k for k, v in out.items() if v["archive"] == archive}, "union")
    require(out.keys() == allowed, "incomplete sources")
    return out


def inventory(items):
    flat = [w for rec in items.values() for w in rec["row"]["windows"]]
    return dict(
        sites=len(items),
        windows=len(flat),
        archive=dict(Counter(v["archive"] for v in items.values())),
        bytes=sum(v["row"]["bytes"] for v in items.values()),
        flags={k: sum(bool(w["flags"][k]) for w in flat) for k in FLAGS},
        former_pass=sum(w["eligible"] for w in flat),
        technical=sum(w["technical"] for w in flat),
    )


def binding():
    return dict(
        split=split.PIN,
        physical=BIND,
        archives={k: v[1] for k, v in ROOTS.items()},
        collectors={k: list(v) for k, v in COLLECTORS.items()},
    )


def read(directory, group, pin):
    require(group in ("train", "validation"), "no test access")
    seal = (directory / "receipt.json").read_bytes()
    require(sha(seal) == pin, "replaced release")
    summary = json.loads(seal)
    require(summary["binding"] == binding(), "data provenance")
    raw = (directory / (group + ".json.gz")).read_bytes()
    require(sha(raw) == summary[group]["sha256"], "group digest")
    items = json.loads(gzip.decompress(raw))
    require(items.keys() == set(split.groups()[group]), "wrong assignment")
    for site, record in items.items():
        validate(site, record["row"], record["archive"], record["batch"])
    require(inventory(items) == summary[group]["summary"], "coverage")
    return items


def publish(directory):
    require(
        re.fullmatch("ibtest0[1-4]", socket.gethostname().split(".")[0])
        and directory.parent.resolve(strict=True) == OUT,
        "free metadata node",
    )
    g = split.groups()
    rows = collect(set(g["train"] + g["validation"]))
    doc = dict(binding=binding(), production_zip_reads=0, training_permission=False)
    directory.mkdir(exist_ok=False)
    for group in ("train", "validation"):
        items = {s: rows[s] for s in g[group]}
        pin = write(directory / (group + ".json.gz"), gzip.compress(encode(items), compresslevel=4, mtime=0))
        doc[group] = dict(sha256=pin, summary=inventory(items))
    identity = write(directory / "receipt.json", encode(doc))
    for group in ("train", "validation"):
        read(directory, group, identity)
    print("signed", identity, doc["train"]["summary"], doc["validation"]["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    publish(p.parse_args().out)
