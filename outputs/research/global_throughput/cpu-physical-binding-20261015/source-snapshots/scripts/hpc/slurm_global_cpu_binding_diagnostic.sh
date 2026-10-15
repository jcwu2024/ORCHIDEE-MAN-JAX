#!/bin/bash
# Non-model binding/cgroup diagnostic only. Never launches benchmark or JAX.
#SBATCH -J orchjax-cpu-bind
#SBATCH -p cntest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:05:00
#SBATCH --no-requeue

set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
S=/rmprog/slurm/v22.05.7/bin
PY=$P/.venvs/orcjax_cpu/bin/python
C=${BINDING_CODE_DIR:?immutable diagnostic checkout required}
R=${BINDING_RUN_ROOT:?unique diagnostic output directory required}
EXPECTED=${BINDING_EXPECTED_COMMIT:?exact diagnostic commit required}
case "$(realpath -m "$C")" in "$P"/runtime/worktrees/*) ;; *) exit 2 ;; esac
case "$(realpath -m "$R")" in "$P"/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015/*) ;; *) exit 2 ;; esac
[[ ${SLURM_CPUS_PER_TASK:-} == 4 && ${SLURM_NTASKS:-1} == 1 ]]
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_PARTITION:-} =~ ^(cntest|cnall)$ ]]
[[ -z ${SLURM_JOB_GPUS:-} && ${SLURM_GPUS:-0} == 0 ]]
export PYTHONDONTWRITEBYTECODE=1
ENTRY=$C/scripts/dev/global_cpu_binding_diagnostic.py

if [[ ${1:-} == --task ]]; then
  [[ $# == 2 || $# == 3 ]]
  LABEL=$2
  "$S/scontrol" show step --details "$SLURM_JOB_ID.$SLURM_STEP_ID" > "$R/$LABEL-step-scontrol.txt"
  options=(--budget 4 --label "$LABEL" --output "$R/$LABEL.json")
  if [[ ${3:-} == --select-distinct ]]; then options+=(--select-distinct --probe-workers); fi
  exec "$PY" -B "$ENTRY" "${options[@]}"
fi

[[ $# == 0 ]]
[[ $(cd "$C" && git rev-parse HEAD) == "$EXPECTED" ]]
[[ -z $(cd "$C" && git status --porcelain --untracked-files=all) ]]
[[ ! -e $R ]]
mkdir -p "$R"
date -u +%FT%TZ > "$R/start-utc.txt"
"$S/scontrol" show job --details "$SLURM_JOB_ID" > "$R/parent-job-scontrol.txt"
"$S/scontrol" show node "$SLURMD_NODENAME" > "$R/node-scontrol.txt"
lscpu -e=CPU,CORE,SOCKET,ONLINE > "$R/lscpu.txt"
if command -v lstopo-no-graphics >/dev/null 2>&1; then
  lstopo-no-graphics --no-io --of console > "$R/hwloc-console.txt" 2> "$R/hwloc-console.stderr" || true
  # The default view can be filtered by the job cpuset and renumber L#.
  # Read full topology without changing affinity or running work on other CPUs.
  hwloc_status=0
  lstopo-no-graphics --whole-system --no-io --of console > "$R/hwloc-whole-system-console.txt" \
    2> "$R/hwloc-whole-system-console.stderr" || hwloc_status=$?
  printf '%s\n' "$hwloc_status" > "$R/hwloc-whole-system-console.status"
fi
"$PY" -B "$ENTRY" --budget 4 --label batch --output "$R/batch.json"
run_step() {
  local label=$1 binding=$2
  shift 2
  local status=0
  "$S/srun" --ntasks=1 --cpus-per-task=4 --cpu-bind="$binding" \
    bash "$C/scripts/hpc/slurm_global_cpu_binding_diagnostic.sh" --task "$label" "$@" || status=$?
  printf '%s\t%s\n' "$label" "$status" >> "$R/variant-exit-codes.tsv"
}
# Same --cpu-bind=cores as the failed physical pilot; no affinity mutation.
run_step current-cores cores
# Observe whether affinity binding, rather than the allocation cgroup, narrows.
run_step unbound none
# Change only own diagnostic process/children, and only after exact cpuset proof.
run_step unbound-selected none --select-distinct
date -u +%FT%TZ > "$R/end-utc.txt"
printf 'diagnostic collection complete; inspect variant statuses and receipts, not a model acceptance\n'
