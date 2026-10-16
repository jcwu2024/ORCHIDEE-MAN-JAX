"""CPU48 real non-dry launcher flow, isolated record-only srun, stdlib only.

Only PROJECT/SLURM_BIN in a temporary launcher copy change. Real Bash and Git
operate on a temporary committed repository. No Python child, model, or Slurm
operation runs. Saved terminal allocation and pending request are distinct raw
fixtures. Use --scratch-root below the project runtime on Explore1000 test nodes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts/hpc/slurm_global_cpu48_independent.sh"
FIXTURES = ROOT / "outputs/research/global_throughput/cpu48-execution-20261016/terminal-15916204"
BASH = shutil.which("bash")
SCRATCH_ROOT = None
OBSERVATIONS = []
EXPORTS = ["ORCHJAX_SLURM_ALLOC_TRES_SOURCE", "ORCHJAX_SLURM_ALLOC_TRES",
           "ORCHJAX_SLURM_ALLOC_CPUS", "ORCHJAX_SLURM_ALLOC_NODES", "ORCHJAX_PARENT_CPU_COUNT",
           "ORCHJAX_CPU48_RUN_TOKEN", "ORCHIDEE_REPO_ROOT", "ORCHIDEE_DATA_ROOT",
           "ORCHIDEE_REFERENCE_ROOT", "ORCHIDEE_OUTPUT_ROOT", "PYTHONDONTWRITEBYTECODE",
           "EXPECTED_EXECUTION_COMMIT", "CPU_REFERENCE_ADMISSION_RECORD",
           "EXPECTED_CPU_REFERENCE_ADMISSION_SHA256", "SLURM_JOB_ID", "SLURM_NTASKS",
           "SLURM_JOB_NUM_NODES", "SLURM_CPUS_PER_TASK"]


def shell_path(path):
    if os.name != "nt":
        return str(path)
    return subprocess.check_output([BASH, "-c", 'cygpath -u "$1"', "fixture", str(path)], text=True).strip()


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    path.chmod(0o755)


def field(record, key, value):
    pattern = r"(?<!\S)" + re.escape(key) + r"=[^\s]*"
    assert len(re.findall(pattern, record)) == 1, key
    return re.sub(pattern, lambda match: key + "=" + value, record)


def cases(raw, pending):
    alloc = field(raw, "TRES", "cpu=48,billing=48,node=12").replace(" TRES=", " AllocTRES=")
    both = raw + " AllocTRES=cpu=48,billing=48,node=12"
    result = [("raw_terminal_TRES", raw, {}, None, "TRES", 0),
              ("AllocTRES", alloc, {}, None, "AllocTRES", 0),
              ("both_consistent", both, {}, None, "AllocTRES+TRES", 0),
              ("raw_pending_range_is_not_allocation", pending, {}, None, None, 2),
              ("pending_even_with_exact_counts", field(field(raw, "JobState", "PENDING"), "NodeList", ""), {}, None, None, 2),
              ("both_conflict", field(both, "TRES", "cpu=48,billing=672,node=12"), {}, None, None, 2),
              ("only_ReqTRES", raw.replace(" TRES=", " ReqTRES="), {}, None, None, 2),
              ("duplicate_TRES_field", raw + " TRES=cpu=48,node=12,billing=48", {}, None, None, 2),
              ("duplicate_AllocTRES_field", alloc + " AllocTRES=cpu=48,node=12,billing=48", {}, None, None, 2),
              ("missing_TRES", re.sub(r"(?<!\S)TRES=[^\s]*", "", raw), {}, None, None, 2)]
    for value in ("", "cpu=48,node=12", "cpu=48,cpu=48,node=12,billing=48", "cpu=48,billing=48,node=12,node=12",
                  "cpu=48.0,node=12,billing=48", "cpu=48,node=12,billing=48x", "cpu=48,node=12-12,billing=48",
                  "cpu=49,node=12,billing=48", "cpu=48,node=12,billing=672", "cpu=48,node=11,billing=48",
                  "cpu=48,node=12,billing=48,gres/gpu=0", "cpu=48,node=12,billing=48,gres/gpu:v100=1",
                  "cpu=48,node=12,billing=48,", "cpu=48,,node=12,billing=48"):
        result.append(("bad_TRES_" + str(len(result)), field(raw, "TRES", value), {}, None, None, 2))
    for key, value in (("NumCPUs", "48.0"), ("NumNodes", "12-12"), ("NumTasks", "13"),
                       ("CPUs/Task", "8"), ("Partition", "gnall"), ("JobId", "111")):
        result.append(("bad_" + key, field(raw, key, value), {}, None, None, 2))
    result.append(("duplicate_NumNodes", raw + " NumNodes=12", {}, None, None, 2))
    for key in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "SLURM_GPUS", "SLURM_GPUS_ON_NODE",
                "SLURM_GPUS_PER_NODE", "SLURM_GPUS_PER_TASK"):
        result.append(("GPU_env_" + key, raw, {key: "0"}, None, None, 2))
    result.extend([
        ("wrong_env_CPU_budget", raw, {"SLURM_CPUS_PER_TASK": "48"}, None, None, 2),
        ("missing_required_env", raw, {"EXPECTED_EXECUTION_COMMIT": ""}, None, None, 1),
        ("pin_mismatch", raw, {"EXPECTED_EXECUTION_COMMIT": "1" * 40}, None, None, 2),
        ("git_HEAD_error", raw, {"STUB_GIT_HEAD_STATUS": "45"}, None, None, 45),
        ("git_status_error", raw, {"STUB_GIT_STATUS_STATUS": "46"}, None, None, 46),
        ("dirty_checkout", raw, {}, "dirty", None, 2),
        ("admission_SHA_mismatch", raw, {"EXPECTED_CPU_REFERENCE_ADMISSION_SHA256": "a" * 64}, None, None, 2),
        ("admission_path_outside", raw, {"CPU_REFERENCE_ADMISSION_RECORD": "/outside/admission.json"}, None, None, 2),
        ("missing_admission", raw, {}, "missing_admission", None, 2),
        ("missing_config", raw, {}, "missing_config", None, 2),
        ("occupied_RUN_ROOT", raw, {}, "occupied", None, 2),
        ("outside_RUN_ROOT", raw, {"RUN_ROOT": "/outside/run"}, None, None, 2),
        ("scontrol_failure", raw, {"STUB_SCONTROL_STATUS": "44"}, None, None, 44),
        ("srun_failure_propagates", raw, {"STUB_SRUN_STATUS": "47"}, None, "TRES", 47),
    ])
    return result


class CPU48LauncherStartup(unittest.TestCase):
    def test_real_non_dry_control_flow(self):
        self.assertTrue(BASH)
        raw = (FIXTURES / "scontrol-one-line.txt").read_text(encoding="utf-8")
        pending = (FIXTURES / "initial-scontrol.txt").read_text(encoding="utf-8")
        actual_git = subprocess.check_output([BASH, "-c", "command -v git"], text=True).strip()
        utilities = {name: subprocess.check_output([BASH, "-c", 'command -v "$1"', "fixture", name], text=True).strip()
                     for name in ("realpath", "sha256sum", "mkdir", "dirname", "date", "cat")}
        for name, scheduler, changes, mutation, source, expected_exit in cases(raw, pending):
            with self.subTest(case=name), tempfile.TemporaryDirectory(prefix="cpu48-startup-", dir=SCRATCH_ROOT) as temporary:
                sandbox = Path(temporary)
                project = sandbox / "project with spaces"
                code = project / "runtime/worktrees/immutable-fixture"
                binary, slurm = sandbox / "bin", sandbox / "slurm"
                trace, argv, exports, record = [sandbox / value for value in ("trace", "argv", "exports", "scheduler")]
                run_root = project / "runtime/outputs/research/global_throughput/server-benchmark/fixture"
                admission = project / "runtime/outputs/research/global_throughput/fixture/admission.json"
                entry = code / "scripts/dev/benchmark_global_cpu48_independent.py"
                env_entry = code / "scripts/dev/global_cpu_child_environment.py"
                config = code / "configs/orchidee_man_250919.yaml"
                prepared = project / "runtime/outputs/research/global_throughput/round4-inputs-remote-canonical/prepared_inputs_remote_64.pkl"
                for path in (admission, entry, env_entry, config, prepared):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("fixture only; never executed or deserialized\n", encoding="utf-8")
                for directory in ("gpu-round4/model", "cpu48-b64-execution-v3-20261012/15820467/scalar"):
                    (project / "runtime/outputs/research/global_throughput" / directory).mkdir(parents=True)
                executable(project / ".venvs/orcjax_cpu/bin/python", '#!/bin/bash\necho UNEXPECTED_PYTHON >> "$STUB_TRACE"\nexit 97\n')
                def git(*args):
                    return subprocess.check_output([BASH, "-c", 'cd "$1"; shift; exec "$@"', "fixture", shell_path(code), actual_git, *args], text=True).strip()
                git("init", "-q")
                git("config", "user.name", "CPU48 fixture")
                git("config", "user.email", "fixture@invalid")
                git("config", "commit.gpgsign", "false")
                git("add", ".")
                git("commit", "-qm", "stdlib startup fixture only")
                head = git("rev-parse", "HEAD")
                for utility, actual in utilities.items():
                    executable(binary / utility, "#!/bin/bash\nexec " + shlex.quote(actual) + ' "$@"\n')
                executable(binary / "git", "#!/bin/bash\n"
                           + 'printf "git %s\\n" "$*" >> "$STUB_TRACE"\n'
                           + '[[ $1 != -C ]] || exit 96\n'
                           + 'if [[ $1 == rev-parse && ${STUB_GIT_HEAD_STATUS:-0} != 0 ]]; then exit "$STUB_GIT_HEAD_STATUS"; fi\n'
                           + 'if [[ $1 == status && ${STUB_GIT_STATUS_STATUS:-0} != 0 ]]; then exit "$STUB_GIT_STATUS_STATUS"; fi\n'
                           + "exec " + shlex.quote(actual_git) + ' "$@"\n')
                executable(slurm / "scontrol", '#!/bin/bash\nprintf "scontrol %s\\n" "$*" >> "$STUB_TRACE"\n'
                           + '[[ ${STUB_SCONTROL_STATUS:-0} == 0 ]] || exit "$STUB_SCONTROL_STATUS"\n'
                           + 'cat "$STUB_SCHEDULER_RECORD"\n')
                executable(slurm / "srun", '#!/bin/bash\nprintf "srun\\n" >> "$STUB_TRACE"\n'
                           + 'printf "%s\\n" "$@" > "$STUB_ARGV"\n'
                           + "for key in " + " ".join(EXPORTS) + '; do printf "%s=%s\\n" "$key" "${!key-}"; done > "$STUB_EXPORTS"\n'
                           + 'printf "record-only srun: no Python/model/Slurm executed\\n"\nexit "${STUB_SRUN_STATUS:-0}"\n')
                record.write_text(scheduler, encoding="utf-8", newline="\n")
                script = sandbox / "launcher.sh"
                text = LAUNCHER.read_text(encoding="utf-8")
                for original, replacement in (("PROJECT=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX", "PROJECT=" + shlex.quote(shell_path(project))),
                                              ("SLURM_BIN=/rmprog/slurm/v22.05.7/bin", "SLURM_BIN=" + shlex.quote(shell_path(slurm)))):
                    self.assertEqual(text.count(original), 1)
                    text = text.replace(original, replacement)
                executable(script, text)
                env = {key: value for key, value in os.environ.items()
                       if not key.startswith(("SLURM_", "SBATCH_", "ORCHJAX_", "ORCHIDEE_", "STUB_"))
                       and key not in {"CODE_DIR", "RUN_ROOT", "EXPECTED_EXECUTION_COMMIT", "CPU_REFERENCE_ADMISSION_RECORD", "EXPECTED_CPU_REFERENCE_ADMISSION_SHA256", "BASH_ENV", "ENV"}}
                env.update(CODE_DIR=shell_path(code), RUN_ROOT=shell_path(run_root), EXPECTED_EXECUTION_COMMIT=head,
                           CPU_REFERENCE_ADMISSION_RECORD=shell_path(admission), EXPECTED_CPU_REFERENCE_ADMISSION_SHA256=hashlib.sha256(admission.read_bytes()).hexdigest(),
                           SLURM_JOB_ID="15916204", SLURM_JOB_PARTITION="cnall", SLURM_NTASKS="12", SLURM_JOB_NUM_NODES="12", SLURM_CPUS_PER_TASK="4",
                           STUB_TRACE=shell_path(trace), STUB_ARGV=shell_path(argv), STUB_EXPORTS=shell_path(exports), STUB_SCHEDULER_RECORD=shell_path(record), PYTHONDONTWRITEBYTECODE="1")
                env.update(changes)
                if mutation == "dirty":
                    (code / "dirty-file").write_text("dirty fixture")
                elif mutation == "missing_admission":
                    admission.unlink()
                elif mutation == "missing_config":
                    config.unlink()
                elif mutation == "occupied":
                    run_root.mkdir(parents=True)
                result = subprocess.run([BASH, "-c", 'export PATH="$1"; exec /bin/bash "$2"', "fixture", shell_path(binary), shell_path(script)],
                                        env=env, capture_output=True, text=True, timeout=20)
                calls = trace.read_text().splitlines() if trace.exists() else []
                arguments = argv.read_text().splitlines() if argv.exists() else []
                exported = dict(line.split("=", 1) for line in exports.read_text().splitlines()) if exports.exists() else {}
                owner = json.loads((run_root / "run-owner.json").read_text()) if (run_root / "run-owner.json").exists() else None
                OBSERVATIONS.append({"case": name, "scheduler_output": scheduler, "exit_code": result.returncode,
                                     "stdout": result.stdout, "stderr": result.stderr, "trace": calls, "srun_count": calls.count("srun"),
                                     "srun_arguments": arguments, "exported_environment": exported, "run_owner": owner,
                                     "expected_source": source, "expected_exit": expected_exit})
                self.assertEqual(result.returncode, expected_exit, result.stdout + result.stderr)
                self.assertNotIn("UNEXPECTED_PYTHON", calls)
                self.assertEqual(calls.count("srun"), int(source is not None))
                if source is None:
                    self.assertIsNone(owner)
                    continue
                self.assertEqual(arguments[:7], ["--nodes=12", "--ntasks=12", "--ntasks-per-node=1", "--cpus-per-task=4", "--cpu-bind=cores", "--kill-on-bad-exit=1", "--wait=20"])
                self.assertEqual(arguments[7:9], ["/usr/bin/time", "-v"])
                self.assertEqual(arguments[10:14], [shell_path(env_entry), "--thread-budget", "1", "--"])
                self.assertEqual(arguments[15], shell_path(entry))
                self.assertEqual(arguments[arguments.index("--cpu-reference-admission-record") + 1], shell_path(admission))
                self.assertEqual(arguments[arguments.index("--output-dir") + 1], shell_path(run_root))
                self.assertEqual(exported["ORCHJAX_SLURM_ALLOC_TRES_SOURCE"], source)
                self.assertEqual([exported[key] for key in ("ORCHJAX_SLURM_ALLOC_CPUS", "ORCHJAX_SLURM_ALLOC_NODES", "ORCHJAX_PARENT_CPU_COUNT")], ["48", "12", "48"])
                self.assertEqual(exported["ORCHIDEE_REPO_ROOT"], shell_path(code))
                self.assertEqual(exported["ORCHIDEE_OUTPUT_ROOT"], shell_path(run_root))
                self.assertEqual(exported["EXPECTED_EXECUTION_COMMIT"], head)
                self.assertEqual(owner["execution_commit"], head)
                self.assertEqual(owner["run_token"], exported["ORCHJAX_CPU48_RUN_TOKEN"])
                self.assertEqual(owner["job_id"], "15916204")


def main():
    global BASH, LAUNCHER, FIXTURES, SCRATCH_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", type=Path, default=LAUNCHER)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--bash", default=BASH)
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument("--report-json", type=Path)
    args = parser.parse_args()
    BASH, LAUNCHER, FIXTURES, SCRATCH_ROOT = args.bash, args.launcher.resolve(), args.fixtures.resolve(), args.scratch_root
    if SCRATCH_ROOT:
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CPU48LauncherStartup))
    if args.report_json:
        versions = {name: subprocess.check_output([BASH, "-c", command], text=True).strip()
                    for name, command in (("bash", "bash --version"), ("git", "git --version"), ("hostname", "hostname"))}
        report = {"schema": "cpu48-real-launcher-startup-v1", "passed": result.wasSuccessful(), "case_count": len(OBSERVATIONS),
                  "launcher_sha256": hashlib.sha256(LAUNCHER.read_bytes()).hexdigest(), "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "fixture_sha256": {name: hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() for name in ("scontrol-one-line.txt", "initial-scontrol.txt")},
                  "runtime_versions": versions, "python": sys.version, "JAX_imported": "jax" in sys.modules,
                  "temporary_source_changes": ["PROJECT assignment", "SLURM_BIN assignment"],
                  "boundary": "actual non-dry launcher, real Git fixture repo; scontrol raw/derived metadata and record-only srun; no child Python/model, allocation, binding, or scientific validation",
                  "cases": OBSERVATIONS}
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
