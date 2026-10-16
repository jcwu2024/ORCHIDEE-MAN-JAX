#!/bin/bash
# Pending explicit paid approval and separately authorized deployment; not run.
set -euo pipefail
# sbatch environment can override #SBATCH directives; remove that input channel.
for sbatch_variable_name in "${!SBATCH_@}"; do unset "$sbatch_variable_name"; done
PROJECT=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
export CODE_DIR=$PROJECT/runtime/worktrees/global-throughput-cpu48-independent-20261016
export EXPECTED_EXECUTION_COMMIT=2b44546da83ebdda11c2f0071744b22e14d028d3
export CPU_REFERENCE_ADMISSION_RECORD=$PROJECT/runtime/outputs/research/global_throughput/cpu48-preparation-20261016/scalar-admission.json
export EXPECTED_CPU_REFERENCE_ADMISSION_SHA256=f729c04c00be5aeb6e0cf49d27b5e571972fb5b45644e1ea6fd2b846bf0762b5
# One allocation,48CPU/12node,0GPU,90min,nonexclusive/no-mem/no-requeue.
# Worst72corehours; unverified CNY3.60/5.04 at0.05/0.07.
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
