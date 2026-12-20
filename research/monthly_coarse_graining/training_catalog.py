"""Training-only access to matched six- and 24-year cases. Never fit or score here."""

import argparse
import csv
import json
from collections import OrderedDict
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import long_fit, long_panel, scale2_long, scale2_teacher, scaling_cohort, shared_data
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

GROUPS = ("10A", "10B", "core29", "expanded")
ARMS = shared_data.fit.FIT_ARMS
SOURCES = tuple(
    dict.fromkeys(scaling_cohort.SOURCES + long_fit.SOURCES + scale2_teacher.SOURCES + ("training_catalog",))
)
NOTE = Path(__file__).with_name("SCALE2_CATALOG.md")


def index(root, folder):
    base = root / "outputs/research/monthly_coarse_graining"
    short = base / "scaling_round1_3fed736e/cohorts"
    raw = (short / "run.json").read_bytes()
    saved = json.loads(raw)
    seals = json.loads((short / "complete.json").read_bytes())
    verify(
        seals == dict(run=sha(raw), cohorts=sha((short / "cohorts.tsv").read_bytes()))
        and saved["physics"] == long_panel.PHYSICS
        and saved["source"] == scripts(scaling_cohort.SOURCES),
        "six-year roster binding",
    )
    short_plan = scaling_cohort.roster(root)
    verify(all(saved[k] == v for k, v in short_plan.items()), "six-year membership changed")
    rows = {}
    for r in short_plan["rows"]:
        if r["status"] == "admitted":
            source = root / short_plan["roots"][r["pool"]] / r["folder"]
            rows[(r["site"], 6)] = (r["pool"], source, source, r)
    groups = {key: short_plan["sets"][key]["ordered_sites"] for key in GROUPS}
    verify(
        [len(groups[k]) for k in GROUPS] == [10, 10, 29, 58] and set(groups["expanded"]) == {k[0] for k in rows},
        "short support",
    )
    shared = base / "shared_20261219"
    old = shared_data.roster(root / short_plan["roots"]["existing"], "train")
    old_long = long_fit.admitted(shared / "long_panel", shared / "long_labels", old, rehash=False)
    for site, r in old_long["rows"].items():
        rows[(site, 24)] = ("original_long", shared / "long_panel", shared / "long_labels", r)
    plan, selection, candidates = scale2_teacher.plan_contract(SimpleNamespace(output=folder), False)
    sealed, digest = scale2_teacher.load_sealed(folder, "long-ext")
    current = scale2_teacher.summary(folder, candidates, selection)
    verify(
        all(sealed[k] == v for k, v in current.items())
        and plan["selection"] == old["selection"]
        and plan["anchors"] == list(old_long["rows"]),
        "extension membership",
    )
    for r in current["rows"]:
        if r["status"] == "admitted":
            source = folder / r["input"]
            verify(
                (r["site"], 24) not in rows and source.resolve().is_relative_to(folder.resolve()),
                "duplicate or moved site",
            )
            rows[(r["site"], 24)] = ("new_long", source, source, r["training"])
    verify(
        all(s in groups["core29"] for s, n in rows if n == 24)
        and all(s == r["site"] and set(r["arms"]) == set(ARMS) for (s, _), (_, _, _, r) in rows.items()),
        "long support",
    )
    evidence = dict(short=seals, original_long=old_long["manifest"], extension=digest, selection=selection)
    return groups, rows, evidence


class TrainingWindows:
    """Bound the case cache, keep normalization local and admit longer labels explicitly."""

    def __init__(self, group, inputs, ident, cache_size=2):
        groups, catalog, self.evidence = inputs
        verify(group in GROUPS and cache_size >= 1, "training group and cache")
        self.ident = ident
        self.rows = {s: catalog[(s, 6)][3] for s in groups[group]}
        self.paths = {k: v for k, v in catalog.items() if k[0] in self.rows}
        self.extended = tuple(s for s in self.rows if (s, 24) in self.paths)
        self.cache_size = cache_size
        self.cases = OrderedDict()

    def case(self, site, years=6):
        key = site, years
        verify(key in self.paths and years in (6, 24), "unavailable site or window")
        if key not in self.cases:
            if len(self.cases) >= self.cache_size:
                self.cases.popitem(last=False)
            kind, folder, _, r = self.paths[key]
            if years == 6:
                case = shared_data.load_case(folder, self.ident, long_panel.PHYSICS, r)
            elif kind == "original_long":
                case = long_fit.case_input(folder, r, self.ident, 8760)
            else:
                verify(kind == "new_long", "unknown input")
                case = scale2_long.case_input(folder, site, r["case"], self.ident, 8760)
            n = 365 * years
            verify(int(case.state.clock) == 35040, "initial clock")
            np.testing.assert_array_equal(case.days.end_clock, 35040 + 48 * np.arange(1, n + 1))
            np.testing.assert_array_equal(case.days.new_year, np.arange(n) % 365 == 0)
            self.cases[key] = case
        self.cases.move_to_end(key)
        return self.cases[key]

    def read(self, site, arm, years=6):
        verify(arm in ARMS, "ordinary arm required")
        c = self.case(site, years)
        _, _, labels, r = self.paths[(site, years)]
        params, z = shared_data.reference(labels, r, c, arm)
        verify(
            z["obs"].shape == (365 * years, 6)
            and np.all(z["carbon.valid"])
            and np.max(np.abs(z["carbon.balance"])) < 1e-8,
            "training targets",
        )
        return params, shared_data.fit.sample(c.site, c.state, c.days, z), z["obs"]

    def coupled(self, site, arm, years=6):
        params, sample, obs = self.read(site, arm, years)
        c = self.case(site, years)
        return (
            c.site,
            c.state,
            params,
            c.days,
            shared_data.joint.Target(obs, sample.target, sample.moisture, sample.roots),
        )

    def normalization_samples(self):
        for site in self.rows:
            for arm in ARMS:
                yield self.read(site, arm, 6)[1]


def paired(a, b):
    """Verify the actual optimizer arguments, after trimming the extra forcing and making targets."""
    import jax

    def check(x, y, *, time=False, atol=0.0):
        leaves, spec = jax.tree.flatten(x)
        other, alt = jax.tree.flatten(y)
        verify(spec == alt and leaves, "training schema")
        total = 0
        largest = 0.0
        for u, v in zip(leaves, other, strict=True):
            if time:
                verify(len(u) == 2190 and len(v) == 8760, "calendar lengths")
                v = v[:2190]
            stats = long_panel.field_report(u, v, atol=atol)
            verify(stats["mismatch"] == 0, "prefix changed")
            total += stats["samples"]
            largest = max(largest, stats["max_abs"] or 0.0)
        return dict(elements=total, max_abs=largest)

    for x, y in [
        (a[4].obs[:, [0, 1, 4, 5]], b[4].obs[:, [0, 1, 4, 5]]),
        (a[4].end.shumdiag, b[4].end.shumdiag),
        (a[4].roots, b[4].roots),
    ]:
        np.testing.assert_array_equal(np.sign(x), np.sign(y[:2190]))
    np.testing.assert_array_equal(a[4].end.humrel > 1e-8, b[4].end.humrel[:2190] > 1e-8)
    return dict(
        initial=check(a[:3], b[:3]),
        forcing=check(a[3], b[3], time=True),
        target=check(a[4], b[4], time=True, atol=long_panel.ATOL),
    )


def readback(inputs, ident):
    import jax

    primary = TrainingWindows("expanded", inputs, ident)
    records = []
    checks = []
    for site in primary.rows:
        for arm in ARMS:
            samples = []
            for years in (6, 24) if site in primary.extended else (6,):
                row = primary.coupled(site, arm, years)
                n = 365 * years
                verify(
                    row[2].shape == (4,)
                    and row[4].end.stempdiag.shape == (n, 48, 11)
                    and row[4].moisture.shape == row[4].roots.shape == (n, 11)
                    and all(np.isfinite(x).all() for x in jax.tree.leaves(row[4])),
                    "finite sample and layers",
                )
                samples.append(row)
                kind, _, _, source = primary.paths[(site, years)]
                records.append(
                    dict(
                        site=site,
                        arm=arm,
                        years=years,
                        source=kind,
                        case=source["case"],
                        label=source["arms"][arm],
                        report=source["report"],
                    )
                )
            if len(samples) == 2:
                checks.append(dict(site=site, arm=arm, **paired(*samples)))
        print(site, len(records), len(checks), flush=True)
    verify(len(checks) == 5 * len(primary.extended) and len(records) == 290 + len(checks), "coverage")
    return records, checks


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    protocol = sha(NOTE.read_bytes())
    inputs = index(args.root, args.extension)
    groups, _, receipts = inputs
    ids = identity(args)
    verify(
        ids["physics"] == long_panel.PHYSICS
        and Path(ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve(),
        "checkout or physical tree",
    )
    rows, checks = readback(inputs, ident)
    verify(
        index(args.root, args.extension) == inputs
        and scripts(SOURCES) == source
        and protocol == sha(NOTE.read_bytes()),
        "changed inputs",
    )
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    with (out / "training.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    extended = [s for s in groups["expanded"] if (s, 24) in inputs[1]]
    record = dict(
        **ids,
        source=source,
        runtime=ident,
        protocol=protocol,
        inputs=receipts,
        groups=groups,
        extended=extended,
        records=len(rows),
        comparisons=checks,
        training_years=[1963, 1986],
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(out / "run.json", record)
    write(
        out / "complete.json",
        dict(run=sha((out / "run.json").read_bytes()), table=sha((out / "training.tsv").read_bytes())),
    )
    print("complete", len(rows), len(checks), record["cpu_s"], record["peak_mib"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "extension", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=10)
    run(cli.parse_args())
