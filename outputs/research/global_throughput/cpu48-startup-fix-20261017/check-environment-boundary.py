"""Execute the unchanged real CPU48 one-thread wrapper into a stdlib sentinel."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
ENTRY = ROOT / "scripts/dev/global_cpu_child_environment.py"
CONFLICTS = {"OMP_NUM_THREADS": "48", "OMP_THREAD_LIMIT": "48", "MKL_NUM_THREADS": "48",
             "OPENBLAS_NUM_THREADS": "48", "NUMEXPR_NUM_THREADS": "48", "JAX_PLATFORMS": "cuda",
             "JAX_ENABLE_X64": "false", "JAX_DISABLE_JIT": "true", "JAX_NUM_CPU_DEVICES": "48",
             "XLA_FLAGS": "--xla_force_host_platform_device_count=48", "TF_NUM_INTRAOP_THREADS": "48"}
EXPECTED = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "JAX_PLATFORMS": "cpu", "JAX_ENABLE_X64": "true",
            "PYTHONDONTWRITEBYTECODE": "1"}


def main():
    sentinel = '''import json,os,sys
keys=[k for k in os.environ if k.startswith(("OMP_","MKL_","OPENBLAS_","NUMEXPR_","JAX_","XLA_","TF_NUM_")) or k=="PYTHONDONTWRITEBYTECODE"]
print(json.dumps({"environment":{k:os.environ[k] for k in keys},"source":os.environ["ORCHJAX_SLURM_ALLOC_TRES_SOURCE"],"run_token":os.environ["ORCHJAX_CPU48_RUN_TOKEN"],"JAX_imported":"jax" in sys.modules,"model_execution":False}))
'''
    command = [sys.executable, "-B", str(ENTRY), "--thread-budget", "1", "--", sys.executable, "-B", "-c", sentinel]
    environment = {**os.environ, **CONFLICTS, "PYTHONDONTWRITEBYTECODE": "1",
                   "ORCHJAX_SLURM_ALLOC_TRES_SOURCE": "AllocTRES+TRES", "ORCHJAX_CPU48_RUN_TOKEN": "sentinel-owner-token"}
    result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    child = json.loads(result.stdout)
    receipt = json.loads(result.stderr.splitlines()[0])
    assert child["environment"] == EXPECTED
    assert child["source"] == "AllocTRES+TRES" and child["run_token"] == "sentinel-owner-token"
    assert not child["JAX_imported"] and not receipt["JAX_imported"]
    assert receipt["status"] == "exec_boundary_ready" and not receipt["unexpected_policy_keys"]
    assert receipt["inherited_transport_policy"]["environment"]["OMP_NUM_THREADS"] == "48"
    report = {"schema": "cpu48-one-thread-real-wrapper-sentinel-v1", "status": "PASS",
              "python": sys.version, "wrapper_sha256": hashlib.sha256(ENTRY.read_bytes()).hexdigest(),
              "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
              "injected_conflicts": CONFLICTS, "expected_environment": EXPECTED,
              "scope": "real existing wrapper executed with thread-budget1 into a stdlib Python sentinel; Windows subprocess path; no srun, entry/model or JAX runtime",
              "JAX_imported": False, "model_execution": False}
    (OUT / "environment-boundary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "thread_budget": 1, "JAX_imported": False}))


if __name__ == "__main__":
    main()
