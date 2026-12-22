"""B18 pre-label partition of the original training sites. No scores enter the hash order."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    JAX_PLATFORMS="cpu",
    JAX_ENABLE_X64="1",
    PJRT_NPROC="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
from . import bridge_trace as trace
from . import panel_directions as native
from .compact_audit import read_json, sha
from .delivery_capture import sha as digest
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf/direction")
PLAN = Path(__file__).with_name("BRIDGE_DIRECTION_PROTOCOL.md")
PLAN_SHA = "1285986ab17703ad4fcd30bd7790a3c680d6d364fff51845f4aab0abeaf337b7"
EARLY = "b67fd7343dce11f990654c42f2c283897cec47118bd5d4f9bbfd3d41f302aa04"
ARMS = ("base", "resp_minus", "resp_plus", "alloc_minus", "alloc_plus", "residence_minus", "residence_plus")
SOURCES = tuple(dict.fromkeys((*trace.SOURCES, "panel_directions", "bridge_direction_plan")))


def order_key(site):
    return digest(("ORCHIDEE-MAN-B18-v1/" + site).encode("utf8"))


def split(sites, extended, legacy):
    s, a, b = map(set, (sites, extended, legacy))
    verify(
        len(s) == len(sites) == 58
        and len(a) == len(extended) == 8
        and len(b) == len(legacy) == 7
        and a | b <= s
        and len(a & b) == 3,
        "B18 registered support and overlap",
    )
    new = sorted(s - a - b, key=lambda k: (order_key(k), k))
    verify(len(new) == 46, "B18 six-year candidates")
    return dict(new=new, diagnostic=new[:8], fit=new[8:], extended=sorted(a), legacy=list(legacy))


def definition(root, ident, data):
    early = Path(root) / BASE.parent / "weak/early"
    report = read_json(early / "run.json", EARLY)
    roster = report["roster"]
    legacy = [r["site"] for r in roster["rows"] if r["status"] == "admitted"]
    failed = [r["site"] for r in roster["rows"] if r["status"] != "admitted"]
    verify(
        sha(PLAN) == PLAN_SHA
        and read_json(early / "complete.json")["run"] == EARLY
        and report["group"] == roster["group"] == "train"
        and roster["selection"] == native.SELECTION
        and roster["prefix"] == len(roster["rows"]) == 8
        and failed == ["219.0-109.0"]
        and not set(failed) & set(data.rows)
        and report["physics"] == trace.replay.PHYSICS
        and report["runtime"] == data.ident == ident
        and list(report["physical"]) == legacy
        and set(native.ARMS) - set(native.LINKED) == set(ARMS),
        "B18 early training roster",
    )
    for r in roster["rows"]:
        if r["status"] == "admitted":
            verify(
                all(r[k] == data.rows[r["site"]][k] for k in ("case", "report", "arms")), "B18 changed six-year teacher"
            )
    result = split(data.rows, data.extended, legacy)
    return dict(
        **result,
        protocol=PLAN_SHA,
        early=EARLY,
        source=scripts(SOURCES),
        runtime=ident,
        selection=data.evidence,
        roster=data.rows,
        legacy_failed=failed,
        group="train",
        clocks=[35040, 140160],
        intervention={a: list(native.ARMS[a]) for a in ARMS},
        order={s: order_key(s) for s in result["new"]},
    )


def selection(root, ident, data):
    path = Path(root) / BASE / "selection"
    seal = read_json(path / "complete.json")
    record = read_json(path / "run.json", seal["run"])
    expected = definition(root, ident, data)
    verify(
        record["physics"] == trace.replay.PHYSICS
        and record["precision"] == "float64"
        and record["backend"] == "cpu"
        and all(record[k] == v for k, v in expected.items())
        and seal == dict(run=seal["run"], new=46, diagnostic=8, fit=38),
        "B18 changed selection",
    )
    return record, seal["run"]


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    verify(
        args.output.resolve() == (args.root / BASE / "selection").resolve()
        and not args.output.exists()
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B18 selection scope",
    )
    data = trace.inputs(args.root, ident)
    record = dict(**ids, **definition(args.root, ident, data))
    record.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), new=46, diagnostic=8, fit=38))
    r, key = selection(args.root, ident, data)
    print(key, r["diagnostic"], len(r["fit"]), flush=True)


if __name__ == "__main__":
    run(cli)
