"""Offline timing of five legacy/current separations and three signature exceptions.

Only train/dev physical packets. Daily paired differences here have no release
or paper vote. The two trajectories are never continued from each other.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import baseline, restore
from ..renewal import alignment, events, records
from . import daily_check, decisions, metrics, regression, station, verification
from .route_audit import write_table
from .window_review import source

CHECK = "4f886198111bc4beb084b081ac1fa6b83caa5177d0a97c2a9fc894f71ac09940"
REGRESSION = "39188decfba590d77f8952fdfe59e89575ec811aab5dd76ecff214c8ac6f426a"
LEGACY = "587ed91e1e3888084a01248ade731e8d891fc49c"
# Diagnostic cases only. These never enter model dispatch or admission.
CASES = ("319.0-073.0", "331.0-067.0", "273.0-103.0", "167.0-101.0", "263.0-107.0")
ROLES = ("train", "dev")
COMMON = (
    "controls date0 effective flags forcing_indices initial materials njsc salinity seed_gC "
    "site template_index templates tide"
).split()


def inputs(legacy, current, key, role):
    new = current["input"]
    paper = legacy["paper"]
    verify(
        legacy["candidate"] == LEGACY
        and legacy["site"] == current["key"] == key
        and legacy["isolation"] == current["role"] == role
        and role in ROLES
        and not legacy["training"]
        and not legacy["release"]
        and legacy["status"] == "completed"
        and current["status"] == "complete"
        and current["validated_days"] == 18250,
        "physical scope",
    )
    verify(
        paper["deck"] == new["deck"]
        and paper["parameter_readback"] == new["parameters"]
        and paper["arjv"] == new["arjv"]
        and all(legacy[k] == new[k] for k in COMMON),
        "legacy input or parameters differ",
    )
    verify(len(legacy["years"]) == len(new["weather"]) == 50, "coverage")
    for y, x, v in zip(range(1961, 2011), legacy["years"], new["weather"], strict=True):
        verify(
            x["year"] == v["year"] == y
            and x["co2"] == v["co2"]
            and x["first_forcing"] == v["first_forcing"]
            and x["forcing_sha256"] == v["original_sha"]
            and x["raw_hash"] == v["raw"]
            and x["half_hash"] == v["half"],
            f"weather {y}",
        )


def differences(old, new):
    """Report byte differences even at equal numeric values, e.g., a negative zero."""
    verify(old.keys() <= new.keys(), "missing projected field")
    for name, a in sorted(old.items()):
        b = new[name]
        verify(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all() and np.isfinite(b).all(), name)
        if a.tobytes() == b.tobytes():
            continue
        unequal = a.ravel().view(f"V{a.itemsize}") != b.ravel().view(f"V{b.itemsize}")
        i = int(np.flatnonzero(unequal)[0])
        yield dict(
            field=name,
            count=int(unequal.sum()),
            index=",".join(map(str, np.unravel_index(i, a.shape))),
            old=a.flat[i],
            new=b.flat[i],
            peak=abs(a.astype(float) - b.astype(float)).max(),
        )


def split_days(new, old, h, d):
    """Locate observed switches separately from the daily ten-column numerical test."""
    n = len(new)
    verify(new.shape == old.shape == (n, 10) and np.isfinite(new - old).all(), "day ledger")
    fields = {
        "roots": (h["active_roots"], d["ledger.active_roots"]),
        "growth_water": (h["growth_water"], d["carbon.growth_water"]),
        "uncut": (h["uncut"], d["carbon.maintenance_uncut"]),
    }
    verify(all(a.shape == b.shape == (n,) and np.isfinite([a, b]).all() for a, b in fields.values()), "daily fields")
    a, b = new[:, 0], old[:, 0]
    gap = abs(new - old)
    roots, growth, uncut = fields.values()
    masks = dict(
        numeric=(gap > 1e-8).any(1),
        root_count=roots[0] != roots[1],
        growth=abs(growth[0] - growth[1]) > 1e-8,
        positive=(a > 0) != (b > 0),
        zero=(a == 0) != (b == 0),
        # compact_carbon.fold checks the temperature multipliers, not the
        # reserve credit or the daily cap on the amount actually charged.
        coefficient_flag=uncut[0] != uncut[1],
        gpp=gap[:, 0] > 1e-8,
        npp=gap[:, 1] > 1e-8,
        maint=gap[:, 4] > 1e-8,
        stock=(gap[:, 2:4] > 1e-8).any(1),
    )
    return fields, masks


def inspect_days(h, d, amount, label):
    new = h["days"]
    old = bridge_cold_run.ledger(d, amount)
    for frame in (h, d):
        np.testing.assert_array_equal(frame["clock"], 48 * np.arange(1, 18251))
    fields, masks = split_days(new, old, h, d)
    verify(h["bits"].shape == (18250, 48), "step clock")
    tags = {name: events.flag(h["bits"], name) for name in ("root_cut", "under_mcr", "positive_gpp")}
    counts = daily_check.partition(new[:, daily_check.COLUMNS], old[:, daily_check.COLUMNS])
    edges = {}
    for tag, mask in masks.items():
        counts[tag + "_days"] = int(mask.sum())
        if mask.any():
            i = int(mask.argmax())
            edges.setdefault(i, []).append(tag)
            counts[tag + "_date"] = f"{1961 + i // 365}-{i % 365 + 1:03}"
    names = ("gpp", "npp", "AGB", "BGB", "maint", "growth_resp", "live", "source", "death", "turnover")
    if masks["numeric"].any():
        i = int(masks["numeric"].argmax())
        counts["first_numeric_fields"] = ",".join(
            name for name, x in zip(names, abs(new[i] - old[i]), strict=True) if x > 1e-8
        )
    counts["AGB_delta"] = new[-1, 2] - old[-1, 2]
    counts["BGB_delta"] = new[-1, 3] - old[-1, 3]
    for f, delta in zip(("AGB", "BGB"), (new - old)[:, 2:4].T, strict=True):
        counts[f + "_delta15"] = delta[-1] - delta[35 * 365 - 1]
        counts[f + "_peak"] = abs(delta).max()
    detail = []
    for i, triggers in sorted(edges.items()):
        for j in range(max(0, i - 1), min(i + 2, len(new))):
            row = dict(**label, trigger="+".join(triggers), offset=j - i, year=1961 + j // 365, day=1 + j % 365)
            row.update(k=h["clock"][j], supply_in=h["supply_first"][j], supply_out=h["supply_end"][j])
            for tag, mask in tags.items():
                row[tag + "_slots"] = int(mask[j].sum())
                row[tag + "_first"] = int(mask[j].argmax() + 1) if mask[j].any() else None
            for p, (arm, values) in enumerate((("new", new), ("old", old))):
                for name, data in fields.items():
                    row[arm + "_" + name] = data[p][j]
                for name, v in zip(names, values[j], strict=True):
                    row[arm + "_" + name] = v
            detail.append(row)
    annual = []
    for i in range(50):
        sl = slice(365 * i, 365 * (i + 1))
        end = sl.stop - 1
        delta = new[sl] - old[sl]
        # Entries stay indexed to the actual year of the stock, including
        # the first prescribed year. No fabricated 1960 inventory.
        item = dict(**label, year=1961 + i, k=h["clock"][end])
        item.update({tag + "_days": int(mask[sl].sum()) for tag, mask in masks.items()})
        for j, name in enumerate(names):
            if name in ("AGB", "BGB", "live"):
                item[name + "_end_delta"] = delta[-1, j]
            else:
                item[name + "_total_delta"] = delta[:, j].sum()
        annual.append(item)
    return counts, detail, annual


def compare(home, prior, row, metadata, temp):
    key, role = row["site"], row["role"]
    verify(role in ROLES and role == metadata["role"] and key in CASES, "excluded role or key")
    base = home / "panel-01" / role / key
    label = dict(site=key, role=role)
    with station.bundle(base / "column.zip", verification.PRODUCER, key, role, expected=row["seal"]) as (m, read, pin):
        first, h = read("first"), read("history")
    with restore.physical(prior, key, metadata["readback"], temp) as (tmp, old, file):
        inputs(old, m, key, role)
        baseline.clocks(old)
        initial = dict(step={f"fast.{k}": v for k, v in alignment.by_stage(first, "step").items()})
        initial["step"].update(liquid=first["liquid"], frozen=first["ice"])
        initial["day"] = alignment.by_stage(first, "day")
        changes = []
        counts = dict(
            **label,
            current=pin,
            legacy=sha((tmp / "evidence.zip").read_bytes()),
            paper_first=row["first"],
            warning_k=row["first_warning"],
            snow_input=row["solid_input"],
            freeze_steps=row["hydro_fraction"],
            phase_steps=row["thermal_fraction"],
        )
        for stage, size in (("step", 34), ("day", 47)):
            previous = baseline.array(file.read(f"plain/{stage}1.npz"))
            verify(len(previous) == size, "legacy projections")
            errors = list(differences(previous, initial[stage]))
            counts[stage + "_same_fields"] = size - len(errors)
            changes.extend(dict(**label, stage=stage, **e) for e in errors)
        d = baseline.array(file.read("plain/daily.npz"))
        values, detail, annual = inspect_days(h, d, old["runs"]["plain"]["amount"], label)
        counts.update(values)
    return counts, detail, changes, annual


def startup(home, check):
    """Attribute the nonidentical projections to exact array positions, without updating any vote."""
    path = home / "regression-01"
    meta = records.data(path / "index.json", REGRESSION)
    verify(meta["archive"] == check["source"] and not meta["release"], "regression campaign")
    earlier = {k: m for k, role, _, _, m in regression.signatures(home.parent) if role in ROLES}
    root = home.parent / "20261229-candidate-95/results"
    manifest = records.data(home / "roll-all-01/verified.json", meta["archive"])
    groups = records.data(home / "roll-all-01/run.json", manifest["receipt"])["groups"]
    for role in ROLES:
        group = home / "roll-all-01" / (role + ".zip")
        verify(sha(group.read_bytes()) == groups[role]["sha"], "current signatures")
        with ZipFile(group) as f:
            index = json.loads(f.read("index.json"))
            for row in source(path / (role + ".tsv"), meta["files"][role]):
                if metrics.flag(row["equal"]):
                    continue
                key = row["site"]
                prior = earlier[key]
                batch = {"17784817": "probes-01", "17784927": "panel-01"}[prior["job"]]
                before = root / batch / role / key
                raw = f.read(key + ".json")
                now = json.loads(raw)
                verify(
                    sha(raw) == row["current"]
                    and sha(records.encode(prior)) == row["pin"]
                    and now["key"] == key
                    and row["role"] == role == now["role"]
                    and now["code"] == verification.PRODUCER,
                    "signature ownership",
                )
                if "detail" in index[key]:
                    data = baseline.array(f.read(key + ".npz"))
                    projections = {k: alignment.by_stage(data, k) for k in ("first", "jan")}
                else:
                    # No matched daily reference, hence no projection in the rollup.
                    packet = home / "panel-01" / role / key / "column.zip"
                    digest = index[key]["seal"]["archive"]
                    with station.bundle(packet, verification.PRODUCER, key, role, expected=digest) as (m, read, _):
                        verify(m == now, "different site record")
                        projections = {k: read(k) for k in ("first", "jan")}
                for stage, b in projections.items():
                    a = records.load(before, prior, stage)
                    verify(a.keys() == b.keys() and records.tree_signature(b) == now["files"][stage]["arrays"], stage)
                    for e in differences(a, b):
                        yield dict(site=key, role=role, stage=stage, **e)


def run(home, temp, out):
    verify(temp.is_dir() and not out.exists(), "scratch and new output required")
    base = home / "check-01"
    check = records.data(base / "index.json", CHECK)
    verify(check["producer"] == verification.PRODUCER and not check["release"], "wrong execution")
    prior = home.parent / "20261228-compact-669"
    old, _ = decisions.previous(prior / "review/final")
    tables = dict(cases=[], edges=[], years=[], startup=list(startup(home, check)))
    for role in ROLES:
        rows, _ = metrics.read(base / role, check["groups"][role], role)
        for row in rows["sites"]:
            key = row["site"]
            if key in CASES:
                counts, detail, changes, annual = compare(home, prior, row, old[key], temp)
                tables["cases"].append(counts)
                tables["edges"].extend(detail)
                tables["years"].extend(annual)
                tables.setdefault("cold", []).extend(changes)
    verify(sorted(v["site"] for v in tables["cases"]) == sorted(CASES), "missing station")
    out.mkdir()
    files = {name: write_table(out / (name + ".tsv"), rows) for name, rows in tables.items() if rows}
    meta = dict(
        files=files, producer=verification.PRODUCER, prior=LEGACY, check=CHECK, regression=REGRESSION, release=False
    )
    return records.write(out / "index.json", records.encode(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(run(args.home.resolve(), args.scratch.resolve(), args.out.resolve()))
