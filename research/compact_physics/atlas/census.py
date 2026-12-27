"""One immutable row per training station. Count archived failures independently from static warnings."""

import csv
from collections import Counter

from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment
from . import source

LOCAL = {
    "legacy-01": "4675bc54d012afc6ed76128e6e774ab4bde58abde779ef0a414c0cafe41733e6",
    "plant-01": "1ed07e837f4c8e64b2f02853be1d07da9173dc72142d6b63afbe3e05b902d12b",
    "before-01": "3a3c6d36ac7684bf5ece2af5b0b8c03eb812901761ed071e4836e38ac86f7f04",
    "after-01": "df33cefe24743285e26f53704df4b26252f5cc2483c9247b0b6f7f9edaca886c",
}
DOMAIN = {
    "069.0-115.0": "c91ab75d66dc4c6eda535b8311095f32aaea4822aa29d8d85d4676e61324a12f",
    "219.0-107.0": "d3179c1d7ecbdfd0bf38b79d7e9eb01040b854a6d6c3fd62fd24e37050244244",
    "221.0-105.0": "18bca1af1c4540273ba6c63b34a27f4c20d415d5150994084b8f68874efa2089",
    "221.0-107.0": "e592add439934f360790f57ee1dabcfee5ceef6769d8dde98743581360cca319",
    "223.0-101.0": "5c47e2f2d3e3cb809b0a53a2c2e2ede40ccb2c188088856dcd174dfa86837de7",
    "223.0-103.0": "2cd328c526d18dc78a1717a09d7f26fc0c8c0f3d7655d45fcfd3d05599d7aa5c",
    "225.0-101.0": "8a38fc9bd656d07e065a60de4bbe69aa36d56ba3c1ee833351edc4a53a98c41d",
}
# net5_inventory.py 26-28 and atlas_data.py 276 at D9. No new split.
HELD = {
    "255.0-101.0": "post1995_compact",
    "277.0-105.0": "2004_compact",
    "221.0-087.0": "sand_divergence",
    "281.0-089.0": "state_rstruct",
    "249.0-113.0": "old_cold_limit",
}


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, keys, delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def run(args, record):
    db = source.Snapshot(args.root, record)
    arc = source.checked(db.home / "archive/t07.json", source.T07)
    local = [store.sealed(db.root / source.OUT / name, pin)[0] for name, pin in LOCAL.items()]
    verify(all(r["snapshot"] == source.PIN and r["diagnostic"] for r in local), "local provenance")
    legacy, plant, before, after = [r["sites"] for r in local]
    rows = []
    for s in sorted(db.train, key=lambda s: (s not in db.t07, s)):
        t, r = db.train[s], db.rows[s]
        failures = [k for k, (state, _) in r.items() if state == "failed"]
        pending = [k for k, (state, _) in r.items() if state == "in_progress"]
        out = dict(
            site=s,
            usda=t["njsc"],
            t07=int(s in db.t07),
            warn1961_1995=t["cold_or_snow_1961"],
            warn1996_2010=t["warn15"],
            prior_risk=HELD.get(s, ""),
        )
        if "index-01" in r:
            status, pin = r["index-01"]
            verify(status == "closed" and not failures and not pending, "ambiguous archive")
            i = store.sealed(db.site(s) / "index-01", pin)[0]
            verify(
                i["site"] == s
                and i["role"] == "train"
                and i["split"] == source.SPLIT
                and i["physics"] == source.PHYSICS
                and i["protocol"] == source.PLAN
                and i["eligible"] == (s not in HELD),
                "index identity",
            )
            out.update(
                stage="index-01",
                status="eligible_index" if i["eligible"] else "held_index",
                category=i["category"],
                pin=pin,
            )
        elif failures:
            verify(failures == ["physical-01"] and not pending, "unexpected failed stage")
            f = db.failure(s)
            a = legacy[s]
            b, c = before[s], after[s]
            verify(
                a["original"] == r["physical-01"][1]
                and f["active"] == a["year"]
                and a["clock"] == b["clock"] == c["clock"]
                and a["identity"] == b["identity"] == c["identity"]
                and not b["control"]["bits_different"]
                and not c["control"]["bits_different"],
                "failure binding",
            )
            if s in db.t07:
                verify(arc["items"][f"sites/{s}/physical-01/failure.json"][1] == a["original"], "T07 archive")
            if s in DOMAIN:
                d = store.sealed(db.home / "domain" / s, DOMAIN[s])[0]
                verify(
                    d["failure"] == a["original"]
                    and d["inputs"] == a["input"]
                    and d["clock"] == a["clock"]
                    and d["gpp"] == a["gpp"]
                    and d["before"]["leaf"] == plant[s]["entry"][0],
                    "D9 cross-check",
                )
            out.update(
                stage="physical-01",
                status="failed",
                pin=a["original"],
                year=a["year"],
                day=a["day"],
                step=a["step"],
                clock=a["clock"],
                kind=a["kind"],
                failure=a["reason"],
                predicate="warm_profile" if s not in plant else ",".join(plant[s]["failed_predicates"]),
                min_air_K=a["weather"]["min_air_K"],
                snow=a["weather"]["max_snow"],
                soil_K=a["soil_K"],
                gpp=a.get("gpp", ""),
                leaf_in=plant[s]["entry"][0] if s in plant else "",
                leaf_out=plant[s]["old_exit"][0] if s in plant else "",
                before_event_day=b["local_pass"],
                after_event_day=c["local_pass"],
                after_error=c["error"],
                input=a["input"],
                producer=a["producer"],
            )
        elif pending:
            verify(len(pending) == 1, "unfinished station")
            out.update(stage=pending[0], status="incomplete")
        else:
            verify(not r, "unclassified station")
            out.update(stage="", status="held_unrun" if s in HELD else "no_stage")
        rows.append(out)
    bad = [r for r in rows if r["status"] == "failed"]
    verify(len(bad) == len(legacy) == len(db.failed), "missing station")
    write(args.output / "train.tsv", rows)
    write(args.output / "failures.tsv", bad)
    record.update(
        local=LOCAL,
        domain=DOMAIN,
        counts=dict(Counter(r["status"] for r in rows)),
        failures=dict(Counter(r["kind"] for r in bad)),
        indices=dict(Counter(r["category"] for r in rows if r["status"] == "eligible_index")),
        event_pass=sum(r["after_event_day"] for r in bad),
        t07_failures=sum(r["t07"] for r in bad),
    )
    db.finish()
    print(record["counts"], record["failures"], record["indices"], record["event_pass"])


if __name__ == "__main__":
    experiment.execute(run)
