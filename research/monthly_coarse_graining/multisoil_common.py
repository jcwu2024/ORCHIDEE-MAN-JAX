"""D5 study scope, cold paper decks and immutable local evidence."""

import argparse
import csv
import os
import subprocess
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_cold_native as native
from . import compact_run
from . import teacher50_inventory as roster
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

OUT = roster.BASE / "multisoil_631620da"
HERE = Path(__file__).resolve().parent
PLAN = "5d61e4a33a579e0d3a0b608980d7786ca367230fd68c00bb347707e138d606be"
SITES = {
    "221.0-087.0": 1,
    "221.0-089.0": 3,
    "281.0-089.0": 4,
    "021.0-111.0": 2,
    "101.0-091.0": 5,
    "285.0-089.0": 7,
}
CLASSES = tuple(sorted(SITES.values()))
BACKUP = {"287.0-087.0": 1, "301.0-089.0": 3, "283.0-089.0": 4, "101.0-093.0": 5, "297.0-089.0": 7}

# Default stays D5. Explicit campaigns have separate rosters and receipt identities.
CAMPAIGN = os.environ.get("ORCHIDEE_HYBRID_CAMPAIGN", "")
if CAMPAIGN:
    if CAMPAIGN == "joint_ac0e292d":
        from . import joint_plan as expand_plan
    elif CAMPAIGN == "atlas_f5e254c1":
        from . import atlas_plan as expand_plan
    else:
        from . import expand_plan

    verify(CAMPAIGN == expand_plan.NAME, "unknown hybrid campaign")
    OUT = roster.BASE / expand_plan.NAME
    PLAN = expand_plan.PROTOCOL


def scope(site):
    """No site package lookup until the campaign and pure historical train block are verified."""
    if not CAMPAIGN:
        verify(sha((HERE / "MULTISOIL_PROTOCOL.md").read_bytes()) == PLAN, "study preregistration")
    raw = roster.TABLE.read_bytes()
    verify(sha(raw) == roster.TABLE_SHA256, "frozen D2 roster")
    entries = list(csv.DictReader(raw.decode("utf8").splitlines(), delimiter="\t"))
    if CAMPAIGN:
        return expand_plan.check(site, entries)
    verify(site in SITES or site in BACKUP, "outside D5 pilot")
    cls = (SITES | BACKUP)[site]
    candidates = [r for r in entries if r["block_roles"] == "train" and r["reference_njsc"] == str(cls)]
    if cls == 2:
        verify(any(r["site"] == site and r["priority"] == "P1_train24" for r in candidates), "D2 control site")
    else:
        ordered = sorted(
            (abs(float(r["latitude"])), r["site"])
            for r in candidates
            if r["historical_role"] == "unselected_training_block"
        )
        verify(ordered[int(site in BACKUP)][1] == site, "prespecified pilot rank")
    return cls


def paper(root, site):
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference
    from jax_orchidee.driver.run_def_materialization import materialize_case_run_def_values, read_run_def_values

    scope(site)
    ref = resolve_paper_landpoint_reference(root, site)
    verify(
        ref.layout == "raw_server_copy"
        and ref.output_dir.resolve().is_relative_to((root / roster.PAPER / site).resolve()),
        "resolved paper station",
    )
    values = materialize_case_run_def_values(
        base_used_run_def=ref.used_run_def, case_run_def=ref.run_def, base_is_fortran_used_truth=True
    )
    verify(all(values[k] == "NONE" for k in native.NATIVE) and float(values["TIME_SKIP"]) == 0, "cold run")
    original = read_run_def_values(ref.run_def)
    names = [k + "__00014" for k in native.NAMES]
    v = [float(values[k]) for k in names]
    np.testing.assert_allclose(v, [float(original[k]) for k in names], rtol=0, atol=1e-13)
    deck = "".join(f"{k} = {values[k]}\n" for k in sorted(values)).encode()
    proof = dict(
        site=site,
        year=1961,
        parameter_readback=v[:4],
        arjv=v[4],
        deck=sha(deck),
        original_sha=sha(ref.run_def.read_bytes()),
        used_sha=sha(ref.used_run_def.read_bytes()),
        original=str(ref.run_def.relative_to(root)),
        used=str(ref.used_run_def.relative_to(root)),
        config=sha((root / "configs/orchidee_man_250919.yaml").read_bytes()),
        compared_keys=len(values),
        restart={k: values[k] for k in native.NATIVE},
    )
    return proof, deck


def parser(doc):
    p = argparse.ArgumentParser(description=doc)
    for name in ("root", "cache", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--site", required=True, choices=tuple(expand_plan.SITES if CAMPAIGN else SITES | BACKUP))
    p.add_argument("--cpu", required=True, type=int)
    return p


def station(root, site):
    scope(site)
    return root / OUT / "sites" / site


def _campaign_id():
    modules = ["expand_plan"]
    if expand_plan.__name__.endswith(".joint_plan"):
        modules.append("joint_plan")
    if expand_plan.__name__.endswith(".atlas_plan"):
        modules.extend(("atlas_plan", "expand_blocks", "net5_inventory"))
    return dict(
        name=CAMPAIGN, code=scripts(modules), static=expand_plan.ROSTER, parameter_plan=expand_plan.CORE
    )


def job(args, stage, sources, work):
    started = perf_counter(), process_time()
    cls = scope(args.site)
    verify(args.output.resolve().parent == station(args.root, args.site).resolve(), "output directory")
    verify(args.output.name.startswith(stage + "-"), "output stage")
    if CAMPAIGN and stage == "labels":
        planned = expand_plan.arms(args.root, args.site)
        verify(tuple(args.arms) == tuple(a for a in planned if a in args.arms) and args.arms, "unplanned arms")
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(site=args.site, njsc=cls, stage=stage, plan=PLAN, roster=roster.TABLE_SHA256)
    if CAMPAIGN:
        record["campaign"] = _campaign_id()
    proc = None
    try:
        proc, ident = runtime(args)
        record.update(
            identity(args),
            runtime=ident,
            source=scripts(sources),
            env={k: os.getenv(k) for k in compact_run.ENV},
        )
        verify(record["physics"] == native.PHYSICS and ident["source_sha256"] == store.PACKAGE, "physics")
        verify(Path(record["module"]).resolve().parents[1] == HERE.parents[1], "package path")
        subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
        write(args.output / "inputs.json", record)
        work(args, record)
        verify(record["source"] == scripts(sources), "changed numerical source")
        record.update(**store.elapsed(started), peak_mib=proc.memory_info().peak_wset / 2**20)
        digest = store.seal(args.output, record)
        print("complete", args.site, stage, digest, record["cpu_s"], record["wall_s"], flush=True)
        return digest
    except BaseException as error:
        record.update(
            **store.elapsed(started), error=traceback.format_exc(), reason=str(error), error_type=type(error).__name__
        )
        if proc is not None:
            record.update(peak_mib=proc.memory_info().peak_wset / 2**20)
        write(args.output / "failure.json", record)
        raise


def verified(folder, site, stage, digest=None):
    r, actual = store.sealed(folder, digest)
    verify(r["njsc"] == scope(site) and r["stage"] == stage and r["site"] == site, "wrong run")
    verify(r["physics"] == native.PHYSICS and r["runtime"]["source_sha256"] == store.PACKAGE, "physics")
    verify(r["plan"] == PLAN and r["roster"] == roster.TABLE_SHA256, "study scope")
    if CAMPAIGN:
        verify(r["campaign"] == _campaign_id(), "campaign identity")
    return r, actual
