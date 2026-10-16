#!/bin/bash
# PREPARATION ONLY: pending supervisor acceptance and a NEW exact paid grant.
# No submission is authorized. Old job15916204 grant stays CLOSED1/0.
set -euo pipefail
for sbatch_variable_name in "${!SBATCH_@}"; do unset "$sbatch_variable_name"; done
PROJECT=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
export CODE_DIR=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput-cpu48-startup-fix-20261017
export EXPECTED_EXECUTION_COMMIT=d47ecd91870b1f4d88c70758c8da7e3e341690bb
export CPU_REFERENCE_ADMISSION_RECORD=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu48-startup-fix-20261017/scalar-admission.json
export EXPECTED_CPU_REFERENCE_ADMISSION_SHA256=d7a831105bc2c4df6333014cb64535c463626fc50e9b689b8c7d5a0e70429c1a
# Native Git1.8 compatible: no runtime Git adapter or PATH prefix needed.
# cnall automatic12nodes x1rank x4CPU=48; GPU0,90min,nonexclusive,no-mem,no-requeue.
# Worst72allocated-core-hours; unverified CNY3.60/5.04 at0.05/0.07.
submission=(/rmprog/slurm/v22.05.7/bin/sbatch -p cnall -N12 -n12
  --ntasks-per-node=1 -c4 -t01:30:00 --no-requeue --chdir="$PROJECT"
  "$CODE_DIR/scripts/hpc/slurm_global_cpu48_independent.sh")
if [[ ${1:-} == --dry-run && $# -eq 1 ]]; then
  printf 'remaining_sbatch_variables=%s\n' "${!SBATCH_@}"
  printf 'sbatch_command='; printf '%q ' "${submission[@]}"; printf '\n'
  exit 0
fi
[[ $# -eq 0 ]] || { echo 'usage: proposal [--dry-run]' >&2; exit 2; }
"${submission[@]}"
