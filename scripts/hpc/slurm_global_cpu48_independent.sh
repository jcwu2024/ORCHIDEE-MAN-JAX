#!/bin/bash
# Review object only. New paid execution requires explicit user approval.
#SBATCH -J orchjax-cpu48-b1
#SBATCH -p cnall
#SBATCH --nodes=12
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH -o runtime/logs/global_cpu48_independent_%j.txt
#SBATCH -e runtime/logs/global_cpu48_independent_%j.txt
set -euo pipefail

PROJECT=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
SLURM_BIN=/rmprog/slurm/v22.05.7/bin
CODE_DIR=${CODE_DIR:?set reviewed immutable CPU48 independent execution checkout}
EXPECTED_EXECUTION_COMMIT=${EXPECTED_EXECUTION_COMMIT:?set exact reviewed execution commit}
CPU_REFERENCE_ADMISSION_RECORD=${CPU_REFERENCE_ADMISSION_RECORD:?set newly bound exact candidate admission}
EXPECTED_CPU_REFERENCE_ADMISSION_SHA256=${EXPECTED_CPU_REFERENCE_ADMISSION_SHA256:?set exact new admission SHA256}
CODE_DIR=$(realpath -m "$CODE_DIR")
case "$CODE_DIR" in "$PROJECT"/runtime/worktrees/*) ;; *) echo 'invalid CODE_DIR' >&2; exit 2;; esac
[[ $EXPECTED_EXECUTION_COMMIT =~ ^[0-9a-f]{40}$ && $EXPECTED_CPU_REFERENCE_ADMISSION_SHA256 =~ ^[0-9a-f]{64}$ ]] || exit 2
PYTHON=$PROJECT/.venvs/orcjax_cpu/bin/python
PREPARED_INPUT=$PROJECT/runtime/outputs/research/global_throughput/round4-inputs-remote-canonical/prepared_inputs_remote_64.pkl
GPU_REFERENCE_DIR=$PROJECT/runtime/outputs/research/global_throughput/gpu-round4/model
CPU_REFERENCE_DIR=$PROJECT/runtime/outputs/research/global_throughput/cpu48-b64-execution-v3-20261012/15820467/scalar
RUN_ROOT=${RUN_ROOT:-$PROJECT/runtime/outputs/research/global_throughput/server-benchmark/cpu48-independent-${SLURM_JOB_ID:-dry-run}}
RUN_ROOT=$(realpath -m "$RUN_ROOT")
case "$RUN_ROOT" in "$PROJECT"/runtime/outputs/research/global_throughput/server-benchmark/*) ;; *) echo 'invalid RUN_ROOT' >&2; exit 2;; esac
ENTRY=$CODE_DIR/scripts/dev/benchmark_global_cpu48_independent.py
ENV_ENTRY=$CODE_DIR/scripts/dev/global_cpu_child_environment.py
command=("$SLURM_BIN/srun" --nodes=12 --ntasks=12 --ntasks-per-node=1 --cpus-per-task=4
  --cpu-bind=cores --kill-on-bad-exit=1 --wait=20
  /usr/bin/time -v "$PYTHON" "$ENV_ENTRY" --thread-budget 1 -- "$PYTHON" "$ENTRY"
  --prepared-input "$PREPARED_INPUT" --gpu-reference-dir "$GPU_REFERENCE_DIR"
  --cpu-reference-dir "$CPU_REFERENCE_DIR" --cpu-reference-admission-record "$CPU_REFERENCE_ADMISSION_RECORD"
  --expected-cpu-reference-admission-sha256 "$EXPECTED_CPU_REFERENCE_ADMISSION_SHA256"
  --expected-gpu-reference-sha256 a3a871e69d8bcb06565f463da43f864938aa5cedeb998cd61c2f1224c14555b6
  --config "$CODE_DIR/configs/orchidee_man_250919.yaml" --truth-root "$PROJECT"
  --output-dir "$RUN_ROOT" --cache-root "$RUN_ROOT/scalar-worker-cache"
  --startup-global-deadline-seconds 3600)
if [[ ${1:-} == --dry-run && $# -eq 1 ]]; then
  printf 'fixed_plan: partition=cnall nodes=12 tasks=12 cpus_per_task=4 total_cpus=48 gpu=0 wall=01:30:00 nonexclusive=true memory_reservation=none no_requeue=true\n'
  printf 'execution_commit=%q command=' "$EXPECTED_EXECUTION_COMMIT"
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi
[[ $# -eq 0 ]] || { echo 'usage: launcher [--dry-run]' >&2; exit 2; }
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_PARTITION:-} == cnall && ${SLURM_NTASKS:-} == 12 && ${SLURM_JOB_NUM_NODES:-} == 12 && ${SLURM_CPUS_PER_TASK:-} == 4 ]] || exit 2
for path in "$PYTHON" "$ENTRY" "$ENV_ENTRY" "$PREPARED_INPUT" "$GPU_REFERENCE_DIR" "$CPU_REFERENCE_DIR" "$CPU_REFERENCE_ADMISSION_RECORD"; do
  [[ -e $path ]] || { echo "missing: $path" >&2; exit 2; }
done
[[ $(git -C "$CODE_DIR" rev-parse HEAD) == "$EXPECTED_EXECUTION_COMMIT" ]] || { echo 'execution pin mismatch' >&2; exit 2; }
[[ -z $(git -C "$CODE_DIR" status --porcelain --untracked-files=all) ]] || { echo 'execution checkout must be clean' >&2; exit 2; }
[[ ! -e $RUN_ROOT ]] || { echo 'RUN_ROOT must be new; no resume or implicit retry' >&2; exit 2; }
job_record=$("$SLURM_BIN/scontrol" show job -o "$SLURM_JOB_ID")
allocated_tres= allocated_cpus= allocated_nodes=
for item in $job_record; do
  case "$item" in AllocTRES=*) allocated_tres=${item#AllocTRES=};; NumCPUs=*) allocated_cpus=${item#NumCPUs=};; NumNodes=*) allocated_nodes=${item#NumNodes=};; esac
done
[[ $allocated_cpus == 48 && $allocated_nodes == 12 && -n $allocated_tres ]] || { echo 'requires parent48 CPU/12node exact allocation' >&2; exit 2; }
export ORCHJAX_SLURM_ALLOC_TRES=$allocated_tres
export ORCHJAX_SLURM_ALLOC_CPUS=$allocated_cpus
export ORCHJAX_SLURM_ALLOC_NODES=$allocated_nodes
export ORCHJAX_PARENT_CPU_COUNT=48
export ORCHJAX_SLURM_ALLOC_TRES_SOURCE=AllocTRES
export PYTHONDONTWRITEBYTECODE=1
export ORCHIDEE_REPO_ROOT=$CODE_DIR
export ORCHIDEE_DATA_ROOT=$PROJECT/runtime/data
export ORCHIDEE_REFERENCE_ROOT=$PROJECT/reference
export ORCHIDEE_OUTPUT_ROOT=$RUN_ROOT
mkdir -p "$(dirname "$RUN_ROOT")" "$PROJECT/runtime/logs"
mkdir "$RUN_ROOT" || { echo 'RUN_ROOT already claimed; no concurrent entry/resume' >&2; exit 2; }
export ORCHJAX_CPU48_RUN_TOKEN="$SLURM_JOB_ID-$$-$RANDOM-$RANDOM"
printf '{"schema":"cpu48-independent-launch-owner-v1","job_id":"%s","run_token":"%s","execution_commit":"%s"}\n' \
  "$SLURM_JOB_ID" "$ORCHJAX_CPU48_RUN_TOKEN" "$EXPECTED_EXECUTION_COMMIT" > "$RUN_ROOT/run-owner.json"
printf '%s\n' "$job_record" > "$RUN_ROOT/parent-allocation.txt"
date -u +%FT%TZ > "$RUN_ROOT/launch-utc.txt"
# One blocking step, no background children or node-wide reservation. srun
# propagates rank failure; Slurm90min remains the hard whole-allocation limit.
"${command[@]}"
