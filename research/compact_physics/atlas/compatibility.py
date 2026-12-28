"""Which released fields changed? Compare accepted cases to the previous unified runs and the actual pinned D9 caches."""

import re

import numpy as np

from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment, phase_long, unified
from . import census, consumer, delivery, replay, source


def observe(rows, ref, now, offset):
    """Confine the masks to the recorded quantities. No inference of a network branch or gradient."""
    for key in cache.TARGETS:
        a, b = ref[key], now[key]
        verify(len(a) == 1825 and a.shape == b.shape and a.dtype == b.dtype, "target block")
        columns = ("GPP", "NPP", "AGB", "BGB", "maintenance", "growth_respiration") if key == "obs" else (key,)
        for j, col in enumerate(columns):
            x, y = (v[:, j] if key == "obs" else v for v in (a, b))
            row = rows.setdefault(
                col, dict(values=0, different=0, max_abs=0.0, max_day=0, zero_mismatch=0, sign_mismatch=0)
            )
            err = abs(y - x)
            row["values"] += int(x.size)
            row["different"] += int((x != y).sum())
            row["zero_mismatch"] += int(((x == 0) != (y == 0)).sum())
            row["sign_mismatch"] += int((np.sign(x) != np.sign(y)).sum())
            if err.max() > row["max_abs"]:
                row.update(
                    max_abs=float(err.max()), max_day=offset + int(np.argmax(err.reshape(len(x), -1).max(1))) + 1
                )


def old_blocks(db, s, old):
    link = db.rows[s]["index-01"]
    verify(link == ["closed", old["index"]], "index")
    r = store.sealed(db.site(s) / "index-01", old["index"])[0]
    verify(
        r["eligible"]
        and r["site"] == s
        and r["role"] == "train"
        and r["category"] == "strict"
        and r["split"] == source.SPLIT
        and r["protocol"] == source.PLAN
        and old["cache"] == r["pins"]["cache"]
        and old["batch"] == r["batch"]
        and old["provider"] == r["provider"] in ("expand_837c9fb5", "multisoil_631620da")
        and r["cache_dir"] in ("cache-01", "cache-04"),
        "different provider",
    )
    where = db.root / consumer.D9_BASE / r["provider"] / "sites" / s / r["cache_dir"]
    report = store.sealed(where, old["cache"])[0]
    for first, last in cache.PERIODS:
        token = report["arms"]["base"]["files"][str(last)]
        fields = cache.read_fields(where / f"base-{last}.npz", token, report["format"])
        for year in range(first + 4, last + 1, 5):
            j = (year - first - 4) * 365
            yield year, {k: x[j : j + 1825] for k, x in fields.items()}


def run(args, record):
    db = source.Snapshot(args.root, record)
    root = args.root / source.OUT
    name, pin = args.candidate
    verify(re.fullmatch(r"delivery-\d{2}", name), "delivery")
    report = store.sealed(root / name, pin)[0]
    verify(
        report["snapshot"] == source.PIN and not report["selection_change"] and report["physics"] == record["physics"],
        "study",
    )
    file, digest = report["proof"]
    verify(re.fullmatch(r"evidence-\d{2}\.json", file), "manifest")
    manifest = source.checked(root / "provenance" / file, digest)
    output = []
    record.update(proof=args.candidate, diagnostic=True, d9_published=False, sites={})
    for s in replay.PANEL:
        links = manifest["stations"][s]
        newer, stamp = links["station"]
        verify(s in db.train and re.fullmatch(re.escape("station-" + s + "-") + r"\d{2}", newer), "station")
        _, r = unified._selection(root / newer, stamp)
        if not r["passed"]:
            record["sites"][s] = dict(selected=r["selected"], station=links["station"], withheld=True)
            continue
        key, token = links["consumer"]
        verify(re.fullmatch(re.escape("consumer-" + s + "-") + r"\d{2}", key), "consumer")
        read = store.sealed(root / key, token)[0]
        verify(
            r["site"] == read["site"] == s
            and read["identity"] == r["identity"]
            and read["station"] == links["station"]
            and not read["d9_published"]
            and read["targets"] == list(cache.TARGETS),
            "readback",
        )
        path, trial = replay.physical(root / newer, r)
        prev = root.parent / "20261226-unified" / ("station-" + s + "-01")
        prev_station = store.sealed(prev, replay.PANEL[s])[0]
        before, prior = replay.physical(prev, prev_station)
        verify(prior["identity"] == trial["identity"] == read["identity"], "different input")
        older = read["old"]
        groups = dict(unified={})
        if older:
            original = old_blocks(db, s, older)
            groups["d9"] = {}
        item = record["sites"][s] = dict(
            station=links["station"],
            consumer=links["consumer"],
            unified=replay.PANEL[s],
            d9=older["index"] if older else None,
            batch_equal=read["identical_to_old"],
            selected=r["selected"],
        )
        for end in store.ENDS:
            label = "labels-" + str(end)
            ref = phase_long.read(before / "labels", prior["runs"]["labels"], label)
            fresh = phase_long.read(path / "labels", trial["runs"]["labels"], label)
            offset = (end - 1965) * 365
            observe(groups["unified"], ref, fresh, offset)
            if older:
                year, legacy = next(original)
                verify(
                    year == end
                    and control.delta(legacy, {k: fresh[k] for k in legacy}) == older["targets"]["blocks"][str(end)],
                    "consumer replay",
                )
                observe(groups["d9"], legacy, fresh, offset)
        if older:
            verify(next(original, None) is None, "extra windows")
        for label, columns in groups.items():
            verify(len(columns) == 20 and columns["GPP"]["values"] == 18250, "uncovered fields")
            for k, metrics in columns.items():
                output.append(dict(site=s, reference=label, field=k, **metrics))
            item[label + "_zero_mismatch"] = sum(c["zero_mismatch"] for c in columns.values())
    path = args.output / "targets.tsv"
    census.write(path, output)
    record["sha256"] = sha(path.read_bytes())
    verify(len(delivery.data(path, record["sha256"])) == len(output), "readback")
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
