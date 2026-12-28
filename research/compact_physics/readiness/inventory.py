"""Resolve the 451 training identities from the final D9 epoch and the earlier Compact experiment."""

import csv
from collections import Counter
from pathlib import Path

from research.monthly_coarse_graining import multisoil_common as common
from research.monthly_coarse_graining import multisoil_physics as physics
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment, transition
from ..atlas import source
from . import pilot, registry, residual

DELIVERY = "96f74587ec05ad35ebdf79d4adf8ee95a7bb23c83e64a6ae0da3283f9cac423e"
ASSESS = {
    "283.0-089.0": "ba9a575072718d7bd470309e104255178a3de06f6b6554ffde6a00f89533993b",
    "287.0-087.0": "0cc1d87e4fead1a1a3d7aae1dfa96234e82c39088826bf0ba9d59774effe747a",
}
HEAT = "new heat profile is outside warm branch"
PLANT = "unsupported daily plant transition"
SNOW = "warm no-snow forcing"
WATER = "water or energy imbalance"
PRIOR = "known quarantined"
REASONS = {"included": "included", HEAT: "warm_profile", SNOW: "snow_input", WATER: "soil_balance", PRIOR: "prior"}
EXITS = {"exit_stock|leaf_floor": "leaf_floor", "negative_gpp": "negative_gpp"}


def write(path, rows):
    verify(len(rows) > 0, "empty report")
    with path.open("x", encoding="utf8", newline="") as out:
        export = csv.DictWriter(
            out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), delimiter="\t", lineterminator="\n"
        )
        export.writeheader()
        export.writerows(rows)
    return dict(sha=sha(path.read_bytes()), count=len(rows))


def before(root):
    home = root / source.OUT
    d = store.sealed(home / "delivery-01", DELIVERY)[0]
    verify(d["snapshot"] == source.PIN and d["physics"] == source.PHYSICS, "early diagnostic")

    def read(k):
        p = home / "delivery-01" / (k + ".tsv")
        return registry.unique(registry.table(p.read_bytes(), d["tables"][k]["sha256"]))

    stations = registry.unique(registry.table((home / "ATLAS_STATIONS.tsv").read_bytes(), registry.STATIONS))
    return stations, read("failures"), read("warnings")


def flags(home, row):
    """Verify issuer, membership and the original rejection. No label file is read here."""
    s = row["site"]
    reason = row["reason"]
    gate = EXITS[row["specific_reason"]] if reason == PLANT else REASONS[reason]
    index = row["index"]
    old = dict(
        d9=gate,
        d9_status=reason,
        d9_detail=row["detail"],
        last_update=int(row["last_update"]),
        batch=row["batch"],
        evidence=row["evidence"],
        remote_review=row["audit"],
        provider=row["provider"],
        prior_strict=row["paired_strict"],
        old_index=index,
        old_inputs=row["inputs"],
        old_year=row["failure_year"],
        old_doy=row["failure_doy"],
        old_step="",
        old_pin=row["domain_pin"],
    )
    path = home / "sites" / s
    if index:
        item = store.sealed(path / "index-01", index)[0]
        category = old["index_category"] = item["category"]
        if s in ASSESS:
            # D9 atlas_ledger attaches a signed post-index assessment only to these two sites.
            audit = store.sealed(home / "assess" / s, ASSESS[s])[0]
            verify(
                audit["site"] == s
                and audit["njsc"] == item["njsc"]
                and audit["through"] == 2010
                and audit["protocol"] == source.PLAN
                and audit["physics"] == source.PHYSICS
                and audit["pins"]["pairs"] == pilot.TRIALS[s]
                and audit["pins"]["index"] == index
                and audit["pins"]["input"] == row["inputs"]
                and str(audit["strict"]) == row["paired_strict"]
                and category == "new_exploratory"
                and audit["method_pass"],
                "D9 final assessment " + s,
            )
            category = "strict" if audit["strict"] else "method"
            old["assessment"] = ASSESS[s]
        verify(
            item["eligible"] == bool(old["last_update"])
            and item["role"] == "train"
            and item["protocol"] == source.PLAN
            and item["split"] == source.SPLIT
            and item["physics"] == source.PHYSICS
            and item["njsc"] == int(row["soil"])
            and item["provider"] == old["provider"]
            and item["site"] == s
            and item["end_clock"] == 876000
            and category == row["evidence"]
            and item["batch"] == row["train_batch_hash"]
            and item["pins"]["inputs"] == row["inputs"],
            "D9 epoch link " + s,
        )
        return old, dict(item["origin"], module=item["module"])
    if reason == PRIOR:
        return old, None
    stage = "input-01" if reason == SNOW else "physical-01"
    failed = source.checked(path / stage / "failure.json", row["detail"])
    verify(
        failed["site"] == s
        and failed["physics"] == source.PHYSICS
        and failed["plan"] == source.PLAN
        and failed["njsc"] == int(row["soil"])
        and failed["reason"].split(" (`check`")[0] == reason
        and str(failed.get("active", "")) == row["failure_year"]
        and not (path / stage / "complete.json").exists(),
        "failure link " + s,
    )
    old["old_inputs"] = failed.get("inputs", "")
    if reason == PLANT:
        event = store.sealed(home / "domain" / s, row["domain_pin"])[0]
        verify(
            event["failure"] == row["detail"]
            and event["site"] == s
            and event["year"] == int(row["failure_year"])
            and event["doy"] == int(row["failure_doy"]) == event["exact_prefix"]
            and event["clock"] == 17520 * (event["year"] - 1961) + 48 * event["doy"]
            and event["inputs"] == failed["inputs"]
            and "|".join(event["reasons"]) == row["specific_reason"],
            "wrong vegetation failure",
        )
        old.update(old_step=48, old_gpp=event["gpp"], old_leaf=event["after"]["leaf"])
    elif reason == WATER:
        pin = residual.BALANCES[s]
        event = store.sealed(home / "balance" / s, pin)[0]
        verify(
            event["site"] == s
            and event["failure"] == row["detail"]
            and event["failed"] == ["soil"]
            and event["limits"] == residual.LIMITS,
            "water receipt",
        )
        old.update(old_doy=event["doy"], old_pin=pin, old_soil_residual=event["residual"]["soil"])
    p = failed["paper"]
    return old, dict(
        original=p["original_sha"],
        used=p["used_sha"],
        parameters=p["parameter_readback"],
        arjv=p["arjv"],
        config=p["config"],
        deck=p["deck"],
        module=failed["module"],
    )


def paper(root, s, original, r):
    with registry.registration(root, s):
        p, deck = common.paper(root, s)
    same = dict(
        original=p["original_sha"],
        used=p["used_sha"],
        parameters=p["parameter_readback"],
        arjv=p["arjv"],
        config=p["config"],
    )
    if original:
        verify(all(original[k] == v for k, v in same.items()), "different source configuration " + s)
        # The archived drive letter only occurs in the unused imposed-vegetation pathname.
        path = "data/INPUTDIR_ZZ/PFT1860_mangr_025deg.nc"
        line = f"VEGETATION_FILE = {(root / path).as_posix()}".encode()
        old = f"VEGETATION_FILE = {(Path(original['module']).parents[1] / path).as_posix()}".encode()
        verify(
            line in deck and original["deck"] in (p["deck"], sha(deck.replace(line, old))),
            "unverified effective deck " + s,
        )
    cfg = dict(flags=transition.check_deck(deck), controls=physics.audit_deck(deck))
    verify(p["config"] == registry.CONFIG and r.setdefault("settings", cfg) == cfg, "nonuniform controls " + s)
    values = {k: v for k, v in (line.split(" = ", 1) for line in deck.decode().splitlines())}
    checks = (
        "IMPOSE_VEG",
        "HYDROL_CWRR",
        "TIDES",
        "READ_TIDE",
        "READ_SALINITY",
        "FIRE_DISABLE",
        "LAND_COVER_CHANGE",
        "PEAT_HYDRO",
        "RIVER_ROUTING",
        "DT_SECHIBA",
        "TIME_SKIP",
    )
    flags = {k: values[k] for k in checks}
    verify(
        values["IMPOSE_VEG"] == "y"
        and all(values[k] == "NONE" for k in p["restart"])
        and float(values["DT_SECHIBA"]) == 1800
        and float(values["TIME_SKIP"]) == 0
        and [float(values[f"SECHIBA_VEGMAX__{i:05}"]) for i in range(1, 15)] == [0.0] * 13 + [1.0]
        and r.setdefault("deck_values", flags) == flags,
        "origin flags " + s,
    )
    return dict(
        zip(("vcmax25", "maint_resp_slope_c", "alloc_min", "residence_time"), p["parameter_readback"], strict=True),
        arjv=p["arjv"],
        local_deck=p["deck"],
        old_deck=original["deck"] if original else "",
        original=p["original_sha"],
        used=p["used_sha"],
    )


def run(args, r):
    db, ledger = registry.check_source(args, r)
    stations, early, snow = before(args.root)
    verify(
        set(early) == set(db.failed)
        and len(early) == 31
        and set(snow) == {s for s, x in ledger.items() if x["reason"] == SNOW}
        and len(snow) == 22
        and set(stations) <= set(ledger),
        "different early roster",
    )
    rows = []
    for s, x in sorted(ledger.items()):
        old, prior = flags(db.home, x)
        row = dict(
            site=s,
            usda=int(x["soil"]),
            d2_soil=registry.historical_classes(args.root)[s],
            default_soil=x["default_soil"],
            block_lon=x["block_lon_index"],
            block_lat=x["block_lat_index"],
            **old,
            **paper(args.root, s, prior, r),
        )
        if s in early:
            check = early[s]
            verify(
                check["pin"] == x["detail"]
                and check["input"] == old["old_inputs"]
                and check["year"] == old["old_year"]
                and (not old["old_doy"] or check["day"] == old["old_doy"]),
                "conflicting event " + s,
            )
            row.update(
                old_doy=check["day"],
                old_step=check["step"],
                early_probe=check["checked_run"],
                early_pin=check["checked_pin"],
                compact_2010=check["compact_2010"],
                new_exit=check["new_exit"],
                exit_clock=check["exit_clock"],
                at_K=check["at_K"],
            )
        if s in snow:
            w = snow[s]
            row.update(
                first_snow_clock=w["first_snow_clock"],
                air_cold_clock=w["air_cold_clock"],
                snow_layer=w["snow_layer"],
                new_exit="forcing",
            )
        if s in stations:
            v = stations[s]
            verify(int(v["usda"]) == row["usda"] and old["old_inputs"] in ("", v["inputs"]), "wrong pilot " + s)
            row.update(compact_report=v["report"], compact_run=v["run"], input_pin=v["inputs"])
        rows.append(row)
    r["source_counts"] = dict(Counter(v["d9"] for v in rows))
    r.update(
        delivery=DELIVERY,
        stations=registry.STATIONS,
        training=write(args.output / "inputs.tsv", rows),
        registration_changes=0,
    )
    db.finish()
    print(r["source_counts"], flush=True)


if __name__ == "__main__":
    experiment.execute(run)
