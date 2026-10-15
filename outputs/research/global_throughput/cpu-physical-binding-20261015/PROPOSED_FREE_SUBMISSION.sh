#!/bin/bash
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015
export BINDING_CODE_DIR=$P/runtime/worktrees/global-cpu-physical-binding-v1
export BINDING_EXPECTED_COMMIT=766423b7762ee9ad42ea2bdc9cadb6d805c9ec47
export BINDING_RUN_ROOT=$E/free-v1
while IFS= read -r option; do unset "$option"; done < <(compgen -A variable SBATCH_)
command=(/rmprog/slurm/v22.05.7/bin/sbatch --parsable --partition=cntest
  --nodes=1 --ntasks=1 --cpus-per-task=4 --time=00:05:00 --no-requeue
  --chdir="$BINDING_CODE_DIR" --export=ALL
  --output="$E/free-v1-%j.log" --error="$E/free-v1-%j.log"
  "$BINDING_CODE_DIR/scripts/hpc/slurm_global_cpu_binding_diagnostic.sh")
if [[ ${1:-} == --dry-run && $# == 1 ]]; then
  printf 'not_submitted: '; printf '%q ' "${command[@]}"; printf '\n'
  exit 0
fi
[[ $# == 0 && ! -e $BINDING_RUN_ROOT ]]
[[ $(cd "$BINDING_CODE_DIR" && git rev-parse HEAD) == "$BINDING_EXPECTED_COMMIT" ]]
[[ -z $(cd "$BINDING_CODE_DIR" && git status --porcelain --untracked-files=all) ]]
cd "$BINDING_CODE_DIR"
exec "${command[@]}"
