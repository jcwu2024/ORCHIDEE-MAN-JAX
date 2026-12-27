"""Recreate D9's two vector-driven examples through the ordinary DIM2 input reader only."""

import tempfile
from argparse import Namespace
from pathlib import Path

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify
from research.monthly_coarse_graining.fit_water import scripts

from .. import experiment
from . import native, source


def compare(home, rebuilt, case):
    original = case.weather
    verify(
        rebuilt["path"] == "fresh"
        and dict(rebuilt["paper"], deck=original["paper"]["deck"]) == original["paper"]
        and rebuilt["paper"]["deck"] == case.local_deck_sha,
        "paper station",
    )
    for key in ("files", "fields", "effective", "materials", "initial_clock", "forcing_indices", "date0", "seed_gC"):
        verify(rebuilt[key] == original[key], "input identity " + key)
    for old, new in zip(original["years"], rebuilt["years"], strict=True):
        for key in ("year", "first", "last", "days", "first_forcing", "co2", "forcing_sha256"):
            verify(old[key] == new[key], "annual forcing " + key)

    def read(path, pin):
        return pkg.read_npz(path, pin)

    def delta(filename, a, b):
        return control.delta(read(case.paths["input"] / filename, a), read(home / filename, b))

    checks = {"initial": delta("initial.npz", original["initial"], rebuilt["initial"])}
    for y in store.ENDS:
        a, b = (x["blocks"][str(y)] for x in (original, rebuilt))
        for kind in ("raw", "half"):
            checks[f"{kind}-{y}"] = delta(f"{kind}-{y}.npz", a[kind], b[kind])
    return dict(detail=checks, **control.summary(checks))


def run(args, record):
    db = source.Snapshot(args.root, record)
    verify(args.case in db.failed, "legacy failure only")
    case = source.Input(db, args.case)
    r = case.weather
    record.update(
        site=case.site,
        identity=case.identity,
        inputs=case.pins["input"],
        upstream=r["path"],
        source=scripts(inputs.SOURCES),
        fresh=dict(njsc=r["njsc"]),
        diagnostic=True,
        headroom=native.budget(),
    )
    with tempfile.TemporaryDirectory(prefix="dim2-", dir=args.cache.parent) as tmp:
        where = Path(tmp)
        with source.registration(case.site):
            inputs.produce(Namespace(root=args.root, site=case.site, output=where), record["fresh"])
        record["delta"] = compare(where, record["fresh"], case)
    verify(not where.exists(), "temporary drivers")
    verify(record["delta"]["bits_different"] == 0, "DIM2 input mismatch")
    db.finish()
    print(case.site, record["delta"]["values"], record["delta"]["bits_different"])


if __name__ == "__main__":
    experiment.execute(run, cases=source.roster())
