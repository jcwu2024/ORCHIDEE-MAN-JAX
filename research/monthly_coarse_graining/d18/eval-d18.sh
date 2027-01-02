#!/bin/bash
#SBATCH --job-name=orchid-d18-eval
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=eval-%j.out
#SBATCH --error=eval-%j.err
# Fixed inference. No fit, gradient, checkpoint mutation, submission or requeue command.
set -euo pipefail
umask 077
here=$(pwd -P)
rev18=${here##*/}
project=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
d18=research/monthly_coarse_graining/d18
[[ "$rev18" =~ ^r(01|02|8[0-3])$ && "$here" == "$project/runtime/transfer/hybrid-d18-eval-01/$rev18" ]]
cd "$project/runtime/transfer/hybrid-d17-20261231/r15"
source research/monthly_coarse_graining/d17/runtime.sh
[[ "$sha" == 1040c792eb8f851d305c8f95f0d8f77f087920c3 ]]
cd "$here"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "refs/experiments/hybrid-d18-eval-01/$rev18")" = "$(cat commit.txt)"
export D18_REF="$(cat commit.txt)"
sha256sum --quiet -c checks.sha256
out=$rt/outputs/research/hybrid-d18-eval-01
[[ "$(realpath "$out")" == "$out" && -w "$out" ]]
if [[ "${1:-}" == check || "${1:-}" == smoke ]]; then
    [[ "$#" == 1 && -z "${SLURM_JOB_ID:-}" && "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    if [[ "$1" == smoke ]];then [[ "$rev18" =~ ^r8[0-3]$ ]];fi
    d17_host
    "$project/.venvs/orcjax_cpu/bin/python" -I -B "$d18/eval_account.py" check
    mode=eval-$1
    target="$out/$rev18-$1"
    d17_env cpu
else
    [[ "$rev18" =~ ^r0[12]$ && "$SLURM_SUBMIT_DIR" == "$here" ]]
    if [[ "$rev18" == r02 ]];then test -s missing.json;fi
    d17_allocated
    target="$out/$rev18-full"
    if [[ "$#" == 0 ]];then
        [[ ! -e "$target" && ! -L "$target" ]]
        scontrol show job -o "$SLURM_JOB_ID"
        exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --cpu-bind=cores bash "$here/$d18/eval-d18.sh" worker
    fi
    [[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ ]]
    d17_host
    d17_devices
    mode=eval-full
    d17_env cuda
fi
[[ ! -e "$target" && ! -L "$target" ]]
py=( "${py[@]:0:2}" D18_REF="$D18_REF" "${py[@]:2}" )
py[${#py[@]}-1]="$here/$d18/entry.py"
exec "${py[@]}" "$mode" "$target"
