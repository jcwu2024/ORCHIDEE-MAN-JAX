"""Audit nominal cold-start training views and the real restart across 1995/96. No index writer or fit."""

import ast
import hashlib
import subprocess
import tempfile
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import jax
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, large_check
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_net as net
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import evidence, experiment, phase_long, phase_scan, transition, unified
from ..atlas import consumer, native, source
from . import registry

SITES = ("141.0-075.0", "249.0-113.0")
FORGE = "106648b2c3902f9c4b537212fbdd19075bd79c6a"
PACK = "e913a3f8b7f226d95144d22b51b60dd5d63b55f2fb7fc245a50a3158f2694200"


def codec():
    """Load the fixed prefix pack and unpack only. Never import a live experiment or its registry."""
    modules = (
        "large_check",
        "daily_fit",
        "daily_boundary",
        "compact_driver",
        "compact_package",
        "teacher50_data",
        "bridge_origin_data",
        "multisoil_net",
        "multisoil_cache",
    )
    verify(
        not experiment.git(
            "diff", "--name-only", FORGE, registry.RC, "--", *(registry.BASE + "/" + k + ".py" for k in modules)
        ),
        "prefix dependency changed",
    )
    ns = dict(np=np, hashlib=hashlib, verify=verify, __package__="research.monthly_coarse_graining")
    for m, pin, defs in (
        ("forge_pool", PACK, ["digest", "pack", "unpack"]),
        ("joint_common", consumer.D9_CODE["joint_common"], ["fingerprint"]),
    ):
        key = FORGE + ":" + registry.BASE + "/" + m + ".py"
        raw = subprocess.check_output(["git", "show", key], cwd=source.ROOT)
        verify(sha(raw) == pin, "prefix codec")
        tree = ast.parse(raw, filename=key)
        tree.body = [d for d in tree.body if isinstance(d, ast.FunctionDef) and d.name in defs]
        verify([d.name for d in tree.body] == defs, "prefix functions")
        exec(compile(tree, key, "exec"), ns)
    return ns


def prove_prefix(short, cache_dir):
    methods = codec()
    with tempfile.TemporaryDirectory(dir=cache_dir.parent, prefix="cold-read-") as tmp:
        dest = Path(tmp) / "example.npz"
        pin = methods["pack"](dest, short)
        new = methods["unpack"](dest, pin)
        report = dict(bytes=dest.stat().st_size, pin=pin, check=cache.compare_batch(short, new), fingerprints={})
        for task in report["check"]:
            a, b = (methods["fingerprint"](net.item(e, task)) for e in (short, new))
            verify(a == b, "prefix tensor changed")
            report["fingerprints"][task] = a
    verify(not Path(tmp).exists(), "temporary prefix")
    return report


def clock_check(fields, sample, days, incoming):
    """Check actual effective arrays, including the shift from exchange inlet to output."""
    n = len(fields["clock"])
    verify(n == 1825 and len(fields) == 54, "five-year block")
    np.testing.assert_array_equal(days.end_clock, fields["clock"])
    np.testing.assert_array_equal(days.new_year[1:], (fields["clock"][:-1] % 17520) == 0)
    if fields["clock"][0] != 48:
        verify(bool(days.new_year[0]), "missing annual flag")
    for k in ("humrel", "qsurf"):
        np.testing.assert_array_equal(fields[k][0, 0], getattr(incoming.fast, k))
        np.testing.assert_array_equal(fields[k][1:, 0], fields["next_" + k][:-1])
        expected = getattr(sample.target, k)
        np.testing.assert_array_equal(expected[:, :47], fields[k][:, 1:])
        np.testing.assert_array_equal(expected[:, 47], fields["next_" + k])
    for k in ("growth", "stempdiag", "shumdiag"):
        np.testing.assert_array_equal(getattr(sample.target, k), fields[k])
    for k in ("moisture", "roots"):
        np.testing.assert_array_equal(getattr(sample, k), fields[k])
    for k in ("lai", "veget", "vcmax", "temp_growth"):
        np.testing.assert_array_equal(fields[k][0], getattr(incoming.plant, k))
    np.testing.assert_array_equal(sample.plant[..., -1], days.new_year)
    return dict(
        first=int(fields["clock"][0]) - 47,
        last=int(fields["clock"][-1]),
        half_hours=48 * n,
        wet_zeros=int((fields["shumdiag"] == 0).sum()),
        negative_steps=int((fields["gpp"] < 0).sum()),
        gpp_max_sum_error=float(abs(fields["gpp"].sum(axis=1) - fields["obs"][:, 0]).max()),
    )


def cut(tree, lo, hi):
    return jax.tree.map(lambda x: x[lo:hi], tree)


def anchors(home, row, start, days, sample):
    """Read all 54 fields from the same ten sealed blocks and all 50 sealed annual restarts."""
    blocks, checks = {}, {}
    before = start["column"]
    for i, y in enumerate(store.ENDS):
        data = phase_long.read(home, row, "labels-" + str(y))
        lo, hi = i * 1825, (i + 1) * 1825
        view = type(sample.sample)(sample.sample.initial, *[cut(v, lo, hi) for v in sample.sample[1:]])
        blocks[str(y)] = clock_check(data, view, cut(days, lo, hi), before)
        np.testing.assert_array_equal(data["obs"], sample.obs[lo:hi])
        for j in range(5):
            key = str(y - 4 + j)
            first, last = j * 365, (j + 1) * 365 - 1
            end = phase_long.restore(phase_long.read(home, row, key), (int(key) - 1960) * 17520).column
            s = end.fast.soil.soil
            compare = dict(
                roots=s.roots,
                us=s.us,
                moisture=s.mc,
                next_humrel=end.fast.humrel,
                next_qsurf=end.fast.qsurf,
                carbon=end.plant.carbon,
                store=end.fast.soil.store,
            )
            for k, v in compare.items():
                np.testing.assert_array_equal(data[k][last], v)
            for k in ("lai", "veget", "vcmax", "temp_growth"):
                np.testing.assert_array_equal(data[k][first], getattr(before.plant, k))
            for k in ("humrel", "qsurf"):
                np.testing.assert_array_equal(data[k][first, 0], getattr(before.fast, k))
            checks[key] = int(end.clock)
            before = end
        del data
    return dict(blocks=blocks, annual=checks)


def cross(home, row, start, days):
    """Compare one uncut 730-day run with the two separately reloaded annual runs and their stored labels."""
    site, params = start["site"], start["params"]

    def saved(y):
        return phase_long.restore(phase_long.read(home, row, str(y)), (y - 1960) * 17520)

    state, boundary = saved(1994), saved(1995)
    interval = cut(days, 34 * 365, 36 * 365)
    report = {}
    args = jax.device_put((site, state, params, interval))
    fn = partial(phase_scan.integrate, labels=True)
    executable, report["build"] = compact_run.compile_checked(fn, *args)
    error, (end, (daily, stats, edge, _, _)) = jax.device_get(executable(*args))
    error.throw()
    observed = {**pkg.flatten(daily), **phase_long.split(edge)}
    verify(len(observed) == 54, "54 fields")
    details = {}
    for y, block, offset, lo in ((1995, 1995, 1460, 0), (1996, 2000, 0, 365)):
        original = phase_long.read(home, row, "labels-" + str(block))
        details[str(y)] = control.delta(
            {k: v[offset : offset + 365] for k, v in original.items()},
            {k: v[lo : lo + 365] for k, v in observed.items()},
        )
        del original
    details["end"] = control.delta(pkg.flatten(saved(1996)), pkg.flatten(end))
    # January on this trajectory is a firstcall, not a new establishment.
    j = 365
    verify(interval.new_year[j] and not interval.new_year[j - 1] and interval.end_clock[j] == 613248, "January clock")
    reset_args = jax.device_put((site, boundary, interval.air.pb[j, 0]))
    reset, report["reset_build"] = compact_run.compile_checked(transition.annual, *reset_args)
    error, first = jax.device_get(reset(*reset_args))
    error.throw()
    f = first.column.fast
    np.testing.assert_array_equal(f.soil.soil.roots, site.initial_roots)
    np.testing.assert_array_equal(f.soil.soil.us, boundary.column.fast.soil.soil.us)
    np.testing.assert_array_equal(first.liquid, boundary.liquid)
    np.testing.assert_array_equal(first.frozen, boundary.frozen)
    np.testing.assert_array_equal(first.column.plant.carbon, boundary.column.plant.carbon)
    verify(bool(first.column.plant.firstcall_season), "no firstcall")
    for name in ("humrel", "qsurf"):
        np.testing.assert_array_equal(observed[name][j, 0], getattr(f, name))
        np.testing.assert_array_equal(observed[name][j, 0], observed["next_" + name][j - 1])
    report.update(
        detail=details,
        control=control.summary(details),
        first_clock=int(state.clock) + 1,
        join=int(first.clock),
        last_clock=int(end.clock),
        changed_root_weights=int(np.count_nonzero(f.soil.soil.roots != observed["roots"][j - 1])),
        reset_roots=f.soil.soil.roots.tolist(),
        december=observed["roots"][j - 1].tolist(),
        january=observed["roots"][j].tolist(),
        previous_us=f.soil.soil.us.tolist(),
        inundation_error=float(abs(observed["inundation"][j] - first.column.inundation)),
        total_thermal=int(stats["thermal_steps"].sum()),
        total_hydro=int(stats["hydro_steps"].sum()),
    )
    return report


def two_years(archive, home, row, report):
    pins = {
        "141.0-075.0": "2b0ac9fd731d5f5be423a1c3d2f2392bbbdfe1b639926e38c42ac5e700b57e69",
        "249.0-113.0": "fd93767e90252ce6c6d64266c4a12b3120cd0b5d0c01b9e26a26b31d9123aec0",
    }
    s = report["site"]
    folder = archive / ("annual-" + s + "-01")
    native_row = store.sealed(folder, pins[s])[0]
    verify(
        all(
            native_row[k] == report[k] for k in ("identity", "inputs", "reference", "arm", "runtime", "physics", "site")
        )
        and native_row["reader_passed"]
        and native_row["days"] == 730
        and native_row["clock"] == [1, 35040],
        "two-year control",
    )
    native_fields = cache.read_fields(folder / "targets.npz", native_row["targets"], native_row["format"])
    labels = phase_long.read(home, row, "labels-1965")
    trial = {k: labels[k][:730] for k in cache.TARGETS}
    verify(set(trial) == set(native_fields), "training view")
    first = 365 + 20

    def window(a):
        return {k: v[first - 1 : first + 3] for k, v in a.items()}

    return dict(
        source=pins[s],
        limits=pairs.state_score(native_fields, trial),
        jan20_23_1962=pairs.state_score(window(native_fields), window(trial)),
        exact_zero_changes={k: int(np.count_nonzero((native_fields[k] == 0) != (trial[k] == 0))) for k in trial},
        exact_sign_changes={k: int(np.count_nonzero(np.sign(native_fields[k]) != np.sign(trial[k]))) for k in trial},
    )


def size_probe(db, case, home, station, physical, cache_dir):
    def timer():
        return perf_counter(), process_time()

    data, batch = consumer.reader(db)
    with tempfile.TemporaryDirectory(dir=cache_dir.parent, prefix="checked-sample-") as tmp:
        path = Path(tmp)
        begin = timer()
        request = consumer.probe(path, case, station, physical, home)
        elapsed = store.elapsed(begin)
        files = {p.name: p.stat().st_size for p in path.rglob("*.npz")}
        verify(len(files) == 5, "two targets, two drivers, one origin")
        begin = timer()
        sample = data(path, request)
        read = store.elapsed(begin)
        fingerprint = batch(sample)
    verify(not path.exists(), "probe files")
    return dict(pack=elapsed, read=read, files=files, batch=fingerprint)


def run(args, r):
    db, ledger = registry.check_source(args, r)
    s = args.case
    t = registry.unique(
        registry.table((args.root / source.OUT / "ATLAS_STATIONS.tsv").read_bytes(), registry.STATIONS)
    )[s]
    home = args.root / source.OUT / t["run"]
    pin = t["report"]
    selection = unified.selected(home, pin)
    _, report = unified._selection(home, pin)
    case = evidence.open_case(args.root, s)
    verify(
        selection.engine == "compact"
        and case.identity == report["identity"] == selection.identity
        and report["site"] == s
        and s in ledger
        and report["runtime"] == r["runtime"],
        "station",
    )
    physical = store.sealed(home / "physical", report["physical"][1])[0]
    verify(
        not physical["control"]["bits_different"]
        and all(
            physical["sources"][k] == r["sources"][k]
            for k in ("phase_scan.py", "phase_long.py", "transition.py", "domain.py")
        ),
        "unexpected kernel",
    )
    r.update(
        site=s,
        station=[home.name, pin],
        terms=FORGE,
        prefix_codec=PACK,
        cpu_room=native.budget(),
        old_epoch=ledger[s]["last_update"],
        index_published=False,
    )
    early = unified.example(args.root, home, pin, last=1995)
    short = large_check.prefix(early, 2)
    r["prefix"] = prove_prefix(short, args.cache)
    del early
    all_years = unified.example(args.root, home, pin, last=2010)
    r["early_from_full"] = cache.compare_batch(short, large_check.prefix(all_years, 2))
    np.testing.assert_array_equal(all_years.obs, selection.days[:, :6])
    _, fingerprint = consumer.reader(db)
    r["batch"] = fingerprint(all_years)
    start, days = case.inputs(2010)
    row = physical["runs"]["labels"]
    r["targets"] = anchors(home / "physical/labels", row, start, days, all_years)
    del all_years, short
    r["native_730"] = two_years(
        (args.root / source.OUT).parent / "20261226-unified", home / "physical/labels", row, report
    )
    r["cross"] = cross(home / "physical/labels", row, start, days)
    r["exact"] = not r["cross"]["control"]["bits_different"] and not r["cross"]["inundation_error"]
    del start, days
    r["packed"] = size_probe(db, case, home / "physical", pin, physical, args.cache)
    verify(r["packed"]["batch"] == r["batch"], "mismatched D9 consumer")
    db.finish()
    print(s, r["exact"], r["cross"]["control"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=SITES)
