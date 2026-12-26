"""D7 per-site bundles. Byte verification is independent of the scientific verdict."""

import shutil
import tempfile
from pathlib import Path
from time import perf_counter

from . import expand_store
from . import joint_common as jc
from . import joint_plan as plan
from . import multisoil_archive as tree
from . import multisoil_bundle as bundle
from . import multisoil_common as common
from .delivery_capture import verify

NAME = "hybrid-joint-ac0e292d"
PARTS = {"data": ("input", "physical", "labels", "control", "cache"), "reference": ("native", "pairs")}
SOURCES = tuple(dict.fromkeys((*jc.SOURCES, *expand_store.SOURCES, "joint_archive")))


def check_site(site, part, reports, pins):
    verify(part in PARTS and set(reports) == set(pins) == set(PARTS[part]), "incomplete station")
    if part == "data":
        shard, ctrl = reports["cache"], reports["control"]
        verify(
            set(shard["arms"]) == set(reports["labels"]["arms"]) == {"base"}
            and shard["control"] == pins["control"]
            and ctrl["physical"] == pins["physical"]
            and ctrl["labels"] == shard["labels"] == pins["labels"]
            and all(reports[k]["inputs"] == pins["input"] for k in PARTS[part] if k != "input")
            and ctrl["passed"]
            and ctrl["trace"]["bits_different"] == 0,
            "unmatched nominal cache " + site,
        )
    else:
        verify(
            reports["native"]["last_clock"] == 876000
            and reports["pairs"]["full"]
            and reports["pairs"]["native"] == pins["native"]
            and reports["pairs"]["through"] == 2010,
            "native coverage " + site,
        )


def run(args, record):
    site, part = args.site, args.part
    verify(common.CAMPAIGN == plan.NAME and common.scope(site) == plan.SITES[site], "D7 only")
    root = tree.checked(args.root / jc.OUT)
    archive = tree.checked(args.archive)
    verify(archive.name == NAME and archive.parent.name == "ORCHIDEE-MAN-JAX", "new D7 archive required")
    stages = {k: k + "-01" for k in PARTS[part]}
    name = f"{part}-{site}-01"
    target = archive / name
    home = root / "sites" / site
    reports, pins = {}, {}
    for key, stage in stages.items():
        reports[key], pins[key] = common.verified(home / stage, site, key)
    check_site(site, part, reports, pins)
    record.update(site=site, part=part, batch=name, pins=pins, stages=stages, free_before=shutil.disk_usage(root).free)
    verify(record["free_before"] > 88 * 2**30, "E: safety margin")
    begin = perf_counter()
    if args.pin:
        token = args.pin
        entries = bundle.inspect(target, token)
    else:
        verify(not target.exists(), "occupied N: bundle")
        token, entries = bundle.pack(root / "sites", target, [site], list(stages.values()), 60)
    record.update(pack_s=perf_counter() - begin, index=token, packed=not args.pin)
    verify(set(entries) == {site + "/" + s for s in stages.values()}, "bundle selection")
    for key, stage in stages.items():
        keypath = site + "/" + stage
        verify(entries[keypath]["files"]["run.json"]["sha256"] == pins[key], "mismatched stage digest")
        verify(tree.scan(root / "sites", keypath) == entries[keypath], "changed member")
    timer = perf_counter()
    checked = bundle.inspect(target, token)
    verify(checked == entries, "unmatched index")
    bundle.readback(target, checked, checked)
    record.update(
        second_read_s=perf_counter() - timer,
        files=sum(len(r["files"]) for r in entries.values()),
        payload=sum(item["size"] for _, _, item in bundle.members(entries)),
        disk_files=len(list(target.iterdir())),
        disk_bytes=sum(p.stat().st_size for p in target.iterdir()),
        free_n=shutil.disk_usage(archive).free,
    )
    if part == "data":
        scratch = tree.checked(args.root / "tmp" / plan.NAME)
        scratch.mkdir(exist_ok=True, parents=True)
        record["restored"] = {}
        for last in (1995, 2010):
            with tempfile.TemporaryDirectory(prefix="d7-view-", dir=scratch) as out:
                info = expand_store.verify_view(
                    target, token, home / stages["cache"], pins["cache"], reports["cache"], last, Path(out)
                )
                record["restored"][str(last)] = info
    record.update(free_after=shutil.disk_usage(root).free)
    print(name, token, record["files"], record["disk_bytes"], flush=True)


if __name__ == "__main__":
    parser = jc.parser(__doc__)
    parser.add_argument("--site", choices=plan.SITES, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--pin", help="reopen an existing bundle using an independently recorded index pin")
    args = parser.parse_args()
    folder = args.root / jc.OUT / "storage" / f"{args.part}-{args.site}-{args.attempt:02}"
    jc.job(args, "archive", folder, SOURCES, run)
