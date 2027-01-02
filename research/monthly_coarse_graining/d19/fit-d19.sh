#!/bin/bash
#SBATCH --job-name=orchid-d19-fit
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=08:59:00
#SBATCH --no-requeue
#SBATCH --output=fit-%j.out
#SBATCH --error=fit-%j.err
# No internal submission. A paid execution requires a separate single-job authorization.
set -euo pipefail
umask 077
here=$(pwd -P)
rev19=${here##*/}
project=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
d19=research/monthly_coarse_graining/d19
tag19=hybrid-d19-fit-01
[[ "$rev19" =~ ^r(01|8[0-9])$ && "$here" == "$project/runtime/transfer/$tag19/$rev19" ]]
cd "$project/runtime/transfer/hybrid-d17-20261231/r15"
source research/monthly_coarse_graining/d17/runtime.sh
[[ "$sha" == 1040c792eb8f851d305c8f95f0d8f77f087920c3 ]]
cd "$here"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "refs/experiments/$tag19/$rev19")" = "$(cat commit.txt)"
export D19_REF="$(cat commit.txt)"
sha256sum --quiet -c checks.sha256
out=$rt/outputs/research/$tag19
[[ "$(realpath "$out")" == "$out" && -w "$out" ]]
mode=${1:-fit}
if [[ "$mode" =~ ^(check|physics|parity|smoke|forecast|verify|gpu)$ ]]; then
    [[ "$#" == 1 && -z "${SLURM_JOB_ID:-}" && ! -e "$out/run-01" ]]
    d17_host
    target="$out/$rev19-$mode"
    [[ ! -e "$target" && ! -L "$target" ]]
    if [[ "$mode" == gpu ]]; then
        [[ "$(hostname -s)" =~ ^(ibc13b02n04|gln01)$ ]]
        d17_idle
        d17_env cuda
        prefix=(timeout -k 10s 600s taskset -c 10-13)
    else
        [[ "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
        if [[ "$mode" == check ]];then
            "$project/.venvs/orcjax_cpu/bin/python" -I -B "$d19/account.py" check
        fi
        d17_env cpu
        prefix=(timeout -k 15s 780s taskset -c 30,31)
    fi
else
    [[ "$rev19" == r01 && "$SLURM_SUBMIT_DIR" == "$here" ]]
    d17_allocated
    if [[ "$#" == 0 ]];then
        [[ ! -e "$out/run-01" && ! -L "$out/run-01" ]]
        scontrol show job -o "$SLURM_JOB_ID"
        exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --cpu-bind=cores bash "$here/$d19/fit-d19.sh" worker
    fi
    [[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ ]]
    d17_host
    d17_devices
    mode=fit
    target="$out/run-01"
    d17_env cuda
    prefix=(/usr/bin/env)
fi
py=( "${py[@]:0:2}" D19_REF="$D19_REF" "${py[@]:2}" )
py[${#py[@]}-1]="$here/$d19/entry.py"
exec "${prefix[@]}" "${py[@]}" "$mode" "$target"
