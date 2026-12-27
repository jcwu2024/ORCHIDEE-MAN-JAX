"""Local one-core evidence runs in fresh folders outside every source checkout."""

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from time import perf_counter, process_time

from research.monthly_coarse_graining import compact_run, memory_inputs
from research.monthly_coarse_graining.delivery_capture import sha, verify

HERE = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE.parents[1], text=True).strip()


def write(folder, data):
    raw = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    (folder / "run.json").write_bytes(raw)
    verify(json.loads((folder / "run.json").read_bytes()) == data, "receipt readback")
    (folder / "complete.json").write_text(json.dumps(dict(report=sha(raw))), encoding="utf8")


def execute(
    work, *, sites=None, cases=None, years=None, traces=False, candidate=False, comparisons=False, restart_trace=False
):
    parser = argparse.ArgumentParser(description=work.__doc__)
    for name in ("root", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    if sites:
        parser.add_argument("--sites", nargs="+", choices=sites, required=True)
    if cases:
        parser.add_argument("--case", choices=cases, required=True)
    if years:
        parser.add_argument("--year", type=int, choices=years, required=True)
    if candidate:
        parser.add_argument("--candidate", nargs=2, required=True, metavar=("NAME", "REPORT_SHA256"))
    if restart_trace:
        parser.add_argument(
            "--restart-trace",
            nargs=2,
            metavar=("NAME", "REPORT_SHA256"),
            help="Match the 141 second-January window. Use each engine's own nominal day-366 end.",
        )
    if comparisons:
        for label in ("pair", "window"):
            parser.add_argument("--" + label, nargs=2, required=True, metavar=("NAME", "REPORT_SHA256"))
    if traces:
        parser.add_argument("--traces", nargs=4, required=True, metavar=("COMPACT", "FIRST", "LATER", "SLOPE"))
    args = parser.parse_args()
    base = (args.root / "outputs/research/compact-physics").resolve()
    verify(args.output.resolve().parent.parent == base, "choose a new campaign/run directory")
    verify(args.cache.resolve().is_relative_to(Path(os.environ["TEMP"]).resolve()), "use private TEMP cache")
    verify(os.environ.get("PJRT_NPROC") == "1", "one worker only")
    start, cpu = perf_counter(), process_time()
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(
        command=sys.argv,
        cwd=str(Path.cwd()),
        python=sys.executable,
        cpu=args.cpu,
        commit=git("rev-parse", "HEAD"),
        physics=git("rev-parse", "HEAD:jax_orchidee"),
        status=git("status", "--short", "--untracked-files=all"),
        sources={p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))},
        data_root=os.getenv("ORCHIDEE_DATA_ROOT"),
        campaign=os.getenv("ORCHIDEE_HYBRID_CAMPAIGN", ""),
    )
    try:
        proc, ident = memory_inputs.runtime(args)
        import jax_orchidee

        verify(Path(jax_orchidee.__file__).resolve().parents[1] == HERE.parents[1], "wrong checkout")
        verify(
            not git("diff", "--name-only", "HEAD", "--", "jax_orchidee", "research/monthly_coarse_graining"),
            "modified upstream",
        )
        record.update(runtime=ident, module=jax_orchidee.__file__, env={k: os.getenv(k) for k in compact_run.ENV})
        work(args, record)
        verify(
            record["sources"] == {p.name: sha(p.read_bytes()) for p in HERE.glob("*.py")}
            and record["commit"] == git("rev-parse", "HEAD"),
            "changed diagnostic source",
        )
        record.update(
            wall_s=perf_counter() - start, cpu_s=process_time() - cpu, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output, record)
        print("complete", args.output, record["cpu_s"], "CPU s", flush=True)
    except BaseException:
        record.update(error=traceback.format_exc())
        (args.output / "failure.json").write_text(json.dumps(record, indent=2), encoding="utf8")
        raise
