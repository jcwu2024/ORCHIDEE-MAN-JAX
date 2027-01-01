#!/bin/bash
#SBATCH --job-name=orchid-d18-fit
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=06:59:00
#SBATCH --no-requeue
#SBATCH --output=fit-%j.out
#SBATCH --error=fit-%j.err
# One authorized allocation only. No submission, requeue or retry from this script.
set -euo pipefail
umask 077
here=$(pwd -P)
rev18=${here##*/}
project=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
d18=research/monthly_coarse_graining/d18
[[ "$rev18" =~ ^r(01|8[0-3])$ && "$here" == "$project/runtime/transfer/hybrid-d18-fit-01/$rev18" ]]
cd "$project/runtime/transfer/hybrid-d17-20261231/r15"
source research/monthly_coarse_graining/d17/runtime.sh
[[ "$sha" == 1040c792eb8f851d305c8f95f0d8f77f087920c3 ]]
cd "$here"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "refs/experiments/hybrid-d18-fit-01/$rev18")" = "$(cat commit.txt)"
export D18_REF="$(cat commit.txt)"
sha256sum --quiet -c checks.sha256
out=$rt/outputs/research/hybrid-d18-fit-01
[[ "$(realpath "$out")" == "$out" && -w "$out" ]]
if [[ "${1:-}" == check || "${1:-}" == smoke ]]; then
    [[ "$#" == 1 && -z "${SLURM_JOB_ID:-}" && "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    d17_host
    "$project/.venvs/orcjax_cpu/bin/python" -I -B "$d18/fit_account.py" check
    mode=fit-$1
    target="$out/$rev18-$1"
    [[ ! -e "$target" && ! -L "$target" ]]
    d17_env cpu
else
    [[ "$rev18" == r01 && "$SLURM_SUBMIT_DIR" == "$here" ]]
    d17_allocated
    if [[ "$#" == 0 ]];then
        [[ ! -e "$out/run-01" && ! -L "$out/run-01" ]]
        scontrol show job -o "$SLURM_JOB_ID"
        exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --cpu-bind=cores bash "$here/$d18/fit-d18.sh" worker
    fi
    [[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ ]]
    d17_host
    d17_devices
    mode=fit-three
    target="$out/run-01"
    d17_env cuda
fi
py=( "${py[@]:0:2}" D18_REF="$D18_REF" "${py[@]:2}" )
py[${#py[@]}-1]="$here/$d18/entry.py"
exec "${py[@]}" "$mode" "$target"
