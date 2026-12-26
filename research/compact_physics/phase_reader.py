"""Read a complete, validated phase candidate as a *research* cold Example.

The acceptance list, historic compact cache, loss, samples and split stay
untouched. No decoding of a hybrid weight file and no optimizer calls.
"""

from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_filters as codec
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import domain, experiment, scope
from .evidence import Frozen


def admitted(folder, pin, site):
    report, _ = store.sealed(folder, pin)
    verify(
        report["site"] == site
        and report["selected"] == "compact"
        and report["input_identity"] == report["identity"]
        and not report["phase_beyond"]
        and not report["events"]
        and not domain.pair_events(report),
        "not a verified Compact pair",
    )
    return report


def example(case, folder, pin, *, last):
    """Read only the requested target prefix from a paired D5/D6 station."""
    cache.periods(last)
    report = admitted(folder, pin, case.site)
    for key, expected in (
        ("identity", case.identity),
        ("arm", "base"),
        ("inputs", case.pins["input"]),
        ("reference", case.pins["native"]),
    ):
        verify(report[key] == expected, "paired request: " + key)
    base = folder.parent / report["candidate"]
    verify(base.resolve().parent == folder.parent.resolve(), "campaign boundary")
    source, _ = store.sealed(base, report["candidate_sha"])
    verify(
        source["identity"] == case.identity
        and source["inputs"] == report["inputs"]
        and source["control"]["bits_different"] == 0,
        "label identity",
    )
    start, days, _, _ = inputs.load(case.paths["input"], case.site, last=last, digest=case.pins["input"])
    return _read_targets(base, source, start, days, start["params"], last)


def _read_targets(base, source, start, days, params, last):
    """Internal reader for prevalidated, uninterrupted labels from a single arm."""
    cache.periods(last)
    verify(not source["control"]["bits_different"], "changed observation path")
    row = source["runs"]["labels"]
    parts = []
    for y in store.ENDS:
        key = "labels-" + str(y)
        block = pkg.read_npz(base / "labels" / (key + ".npz"), row["files"][key])
        verify(len(block) == 54 and row["blocks"][str(y)]["last_clock"] == (y - 1960) * 17520, "block clock")
        np.testing.assert_array_equal(block["clock"], (y - 1965) * 17520 + np.arange(1, 1826) * 48)
        parts.append({k: block[k] for k in cache.TARGETS})
        if y == last:
            break
    fields = cache.join(parts)
    for k in ("humrel", "qsurf"):
        np.testing.assert_array_equal(fields[k][0, 0], getattr(start["column"].fast, k))
        np.testing.assert_array_equal(fields[k][1:, 0], fields["next_" + k][:-1])
    verify(len(fields["obs"]) == len(days.end_clock) and int(start["column"].clock) == 0, "cold interval")
    return cache.example(start, days, fields, params), fields


def check_example(direct, fields):
    """Verify the two cold batch shapes and the exact D5 cache round-trip."""
    initial = direct.case
    packed = codec.unpack(codec.pack(fields))
    verify(control.delta(fields, packed)["bits_different"] == 0, "target encoding")
    restored = cache.example(
        dict(site=initial.site, column=initial.column, params=initial.params, seed=initial.seed),
        initial.days,
        packed,
        direct.params,
    )
    return cache.compare_batch(restored, direct)


def run(args, record):
    name, pin = args.candidate
    folder = args.output.parent / name
    verify(Path(name).name == name and folder.resolve().parent == args.output.parent.resolve(), "campaign boundary")
    case = Frozen(args.root, args.case)
    verify(case.ref["runtime"] == record["runtime"] and case.ref["physics"] == record["physics"], "runtime")
    report = admitted(folder, pin, case.site)
    record.update(
        site=case.site,
        identity=case.identity,
        inputs=case.pins["input"],
        pair=args.candidate,
        checks={},
        arm="base",
        training_ready=False,
        registered=False,
    )
    # Each cutoff is read separately. Never open the later target block from the prefix reader.
    for y in (1995, 2010):
        direct, fields = example(case, folder, pin, last=y)
        checks = check_example(direct, fields)
        if y == 2010:
            selected = pkg.read_npz(folder / "selected.npz", report["selection"])["days"]
            np.testing.assert_array_equal(fields["obs"], selected[:, :6])
        record["checks"][str(y)] = dict(days=len(fields["obs"]), fields=len(fields), batch=checks)
        print(case.site, y, record["checks"][str(y)], flush=True)
    record.update(reader_passed=True)


if __name__ == "__main__":
    experiment.execute(run, cases=scope.PANEL, candidate=True)
