"""Compare each nominal warm trajectory to its archived labels, without training.

In addition to the current Compact/full-JAX comparison, keep the 021 D2
historical control separate and exact. A compatible array schema does not
authorize a numerical substitution in a frozen teacher.
"""

import numpy as np

from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_labels as labels
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_run as blocks
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, native_check, phase_long, phase_pair, phase_window, scope, unified


def compare_legacy(old, fields, state, first, name, supplied, end, one):
    old[name] = control.delta(fields, supplied)
    old["end-" + name] = control.delta(pkg.flatten(dict(column=state)), end)
    if first is not None:
        old["day1"] = control.delta(pkg.flatten(dict(column=first)), one)


def locate(fields, trial):
    """Localize absolute differences without changing the legacy comparison."""
    out = {}
    for k, ref in fields.items():
        if ref.dtype.kind != "f":
            continue
        difference = abs(trial[k] - ref)
        if difference.max() <= 1e-8:
            continue
        where = np.unravel_index(difference.argmax(), difference.shape)
        end = int(fields["clock"][where[0]])
        hourly = k in (*origin.HALF_HOUR, *origin.PROFILES)
        out[k] = dict(
            above_absolute=int((difference > 1e-8).sum()),
            max_abs=float(difference[where]),
            reference=float(ref[where]),
            actual=float(trial[k][where]),
            day=end // 48,
            clock=end - 47 + int(where[1]) if hourly else None,
            index=list(map(int, where)),
        )
    return out


def run(args, record):
    case, start, _ = phase_window.prepare(args.root, args.case, record, last=2010)
    path, main = native_check.linked(args, args.candidate)
    verify(
        main["site"] == case.site
        and main["identity"] == case.identity
        and unified.selected(path, args.candidate[1]).engine == "compact",
        "nominal series",
    )
    folder = path / "physical"
    station = store.sealed(folder, main["physical"][1])[0]
    verify(station["identity"] == case.identity and station["control"]["bits_different"] == 0, "paired physical run")
    row = station["runs"]["labels"]
    lab = case.read("labels")
    original = case.read("control")
    verify(
        original["passed"]
        and original["inputs"] == lab["inputs"] == case.pins["input"]
        and original["labels"] == case.pins["labels"],
        "original warm controls",
    )
    record.update(
        station=args.candidate,
        labels=case.pins["labels"],
        historical_control=case.pins["control"],
        diagnostic=True,
        registered=False,
        targets={},
        peaks={},
        water_thresholds=row["water_thresholds"],
    )
    d2 = case.site == control.OLD_SITE
    if d2:
        verify(row["water_thresholds"] == station["runs"]["plain"]["water_thresholds"] == "legacy2", "D2 scalars")
        source, receipts = control.old_inputs(args.root, case.site, case.paths["input"], record)
        previous = control.OLD_INPUT
        historical = {}
    test = {}
    for y, meta, fields, state, first in labels.read(case.paths["labels"], lab, start["params"]):
        key = str(y)
        trial = phase_long.read(folder / "labels", row, "labels-" + key)
        end = phase_pair.column_only(phase_long.read(folder / "labels", row, key))
        one = phase_pair.column_only(phase_long.read(folder / "labels", row, "day1")) if first is not None else None
        compare_legacy(test, fields, state, first, key, trial, end, one)
        record["peaks"][key] = locate(fields, trial)
        a, b = ({k: z[k] for k in cache.TARGETS} for z in (fields, trial))
        record["targets"][key] = pairs.state_score(a, b)
        if d2:
            item, pin = store.sealed(source / key, receipts[key]["report"])
            h = item["header"]
            verify(
                h["link"]["site"] == case.site
                and h["link"]["arm"] == "base"
                and h["link"]["inputs"] == control.OLD_INPUT
                and h["previous"] == previous
                and h["link"]["params"] == meta["link"]["params"]
                and h["last"] == y,
                "D2 block chain",
            )
            previous, prior, col, dawn = blocks.read_block(source / key, h, expected=pin)
            compare_legacy(
                historical,
                prior,
                col,
                dawn,
                key,
                fields,
                pkg.flatten(dict(column=state)),
                pkg.flatten(dict(column=first)) if first is not None else None,
            )
    if d2:
        verify(dict(detail=historical, **control.summary(historical)) == original["legacy"], "D2 reproduction")
        verify(not original["legacy"]["bits_different"], "original D5 must agree byte for byte with D2")
        record["d2"] = control.summary(historical)
    record["legacy"] = dict(detail=test, **control.summary(test))
    record["legacy_compatible"] = record["legacy"]["bits_different"] == 0
    record["target_excess"] = sum(v["beyond"] for v in record["targets"].values())
    print(case.site, control.summary(test), "target excess", record["target_excess"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=tuple(s for s in scope.PANEL if s != phase_window.COLD), candidate=True)
