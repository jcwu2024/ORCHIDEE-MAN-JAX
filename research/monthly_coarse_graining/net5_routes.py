"""Snapshot published Compact pilot routing metadata only. No Compact imports or trajectory reads."""

import argparse
from pathlib import Path

from . import net5_inventory as inv
from .net5_inventory import need
from .net5_queue import encode

D5 = "fabde2111d969cfd1f1a0a6d314abe8878bcdd2db5d2b914e6e7362eb59f6026"
D6 = "d8d74e2cbd31597ad056122f37fb86625b9c2478cd2076da3cb52faf2ace8253"
STATION = "e4d9a998bca759c992713f0b7d940d2bb5d1b341"
DEFAULT = "d8a361c6e6312a3d1969b7e26029bf5f86263a8a"
COMPAT = "c372b176ac7e4b5ce3074a3f8440c4d35f777153"
ROOT = Path("outputs/research/compact-physics/20261226-unified")
WARM = ("021.0-111.0", "221.0-089.0", "101.0-091.0", "285.0-089.0", "141.0-075.0", "101.0-117.0")
FALLBACK = ("221.0-087.0", "281.0-089.0", "177.0-095.0", "281.0-087.0", "297.0-089.0", "319.0-073.0", "323.0-083.0")
PANELS = {
    "station": (STATION, (*WARM, inv.COLD)),
    "default": (DEFAULT, (WARM[0], WARM[4], inv.COLD)),
    "fallback": (DEFAULT, FALLBACK),
    "compat": (COMPAT, WARM),
}


def route_table(root):
    pins = {}
    for name, token in (("MULTISOIL", D5), ("EXPAND", D6)):
        for entry in inv.table(inv.HERE / (name + "_RUNS.tsv"), token):
            kind = entry["stage"].split("-")[0]
            if kind in ("native", "input"):
                k = (entry["site"], kind)
                need(k not in pins, "ambiguous station reference")
                pins[k] = entry.get("receipt", entry.get("sha256"))
    rows = []
    stations = {}
    for tag, (commit, sites) in PANELS.items():
        for site in sites:
            path = root / ROOT / f"{tag}-{site}-01"
            digest = inv.sha((path / "run.json").read_bytes())
            r = inv.sealed(path, digest)
            need(
                r["site"] == site
                and r["commit"] == commit
                and r["physics"] == inv.TREE
                and r["inputs"] == pins[site, "input"]
                and r["reference"] == pins[site, "native"]
                and r["arm"] == "base"
                and not r["registered"]
                and not r["training_ready"]
                and (r["first_clock"], r["last_clock"], r["through"]) == (1, 876000, 2010),
                "pilot metadata",
            )
            if tag == "station":
                stations[site] = (path.name, digest, r["identity"])
            if tag in ("default", "compat"):
                need(r["identity"] == stations[site][2], "pilot identity")
            if tag == "compat":
                need(
                    tuple(r["station"]) == stations[site][:2]
                    and len(r["targets"]) == 10
                    and r["target_excess"] == sum(v["beyond"] for v in r["targets"].values())
                    and all(v["fields"] == 15 for v in r["targets"].values()),
                    "compatibility link",
                )
            elif tag == "fallback":
                need(
                    r["selected"] == "full_jax"
                    and not r["passed"]
                    and "reader" not in r
                    and [x["reason"] for x in r["events"]] == ["outside_unified_panel"],
                    "routing changed",
                )
            else:
                need(r["selected"] == "compact" and r["passed"] and r["reader_passed"], "pilot path")
                for child in ("pair", "reader"):
                    need(r[child][0] == child, "child scope")
                    item = inv.sealed(path / child, r[child][1])
                    need(
                        item["identity"] == r["identity"] and item["site"] == site and item["physics"] == inv.TREE,
                        "pilot dependency",
                    )
                    if child == "pair":
                        need(item["passed"] and item["selected"] == "compact", "pilot pair")
                    else:
                        need(item["reader_passed"] and item["pair"] == r["pair"], "reader link")
                        for last, days in (("1995", 12775), ("2010", 18250)):
                            b = item["checks"][last]
                            need(
                                (b["days"], b["fields"], b["batch"]["joint"]["fields"]) == (days, 15, 158),
                                "reader window",
                            )
            rows.append(
                dict(
                    site=site,
                    trial=tag,
                    stage=path.name,
                    commit=commit,
                    receipt=digest,
                    inputs=r["inputs"],
                    reference=r["reference"],
                    training_ready=0,
                    route=r.get("selected", ""),
                    reader=r.get("reader_passed", ""),
                    reason="outside_unified_panel" if tag == "fallback" else "",
                    old_compatible=r.get("legacy_compatible", ""),
                    target_excess=r.get("target_excess", ""),
                    product=r.get("product", ""),
                    derivatives_qualified=r.get("derivatives_qualified", ""),
                    subdaily_qualified=r.get("subdaily_processes_qualified", ""),
                )
            )
    return [{key: "NA" if value == "" else value for key, value in row.items()} for row in rows]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--publish", action="store_true", help="only create the D8 routing snapshot in a new file")
    args = cli.parse_args()
    raw = encode(route_table(args.root))
    if args.publish:
        with (args.root / inv.CAMPAIGN / "NET5_ROUTES.tsv").open("xb") as f:
            f.write(raw)
    else:
        need(raw == (inv.HERE / "NET5_ROUTES.tsv").read_bytes(), "routing metadata changed")
    print(len(raw.splitlines()) - 1, inv.sha(raw))
