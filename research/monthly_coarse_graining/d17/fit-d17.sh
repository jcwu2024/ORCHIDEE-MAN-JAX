#!/bin/bash
#SBATCH --job-name=orchid-d17-fit
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:59:00
#SBATCH --no-requeue
#SBATCH --output=d17-fit-%j.out
#SBATCH --error=d17-fit-%j.err
# Default: one D17 epoch, from seed or its own sealed prefix. Only submit with explicit approval.
# A separately approved extension can pass "through N" without changing the pinned source.
# "check" and "check 5" inspect the first or continuation CLI only, without a fit directory.
set -euo pipefail
source research/monthly_coarse_graining/d17/runtime.sh
target=$out/fit-01
[[ ! -L "$target" ]]
through=1
if [[ "${1:-}" == check ]]; then
    [[ "$#" == 1 || ( "$#" == 2 && "$2" == 5 ) ]]
    through=${2:-1}
elif [[ "${1:-}" == through || "${1:-}" == worker ]]; then
    [[ "$#" == 2 && "$2" =~ ^([1-9]|[1-4][0-9]|50)$ ]]
    through=$2
    if (( through > 1 )); then
        for f in binding.json head.json validation-01.json epoch-01.json epoch-01.npz fit-01.json;do
            [[ -s "$target/$f" && ! -L "$target/$f" ]]
        done
    fi
fi
args=("$target" --batch 32 --evaluation-batch 16 --readers 2 --replay nested --through-epoch "$through")
if [[ "${1:-}" == check ]];then
    [[ -z "${SLURM_JOB_ID:-}" && "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    d17_host
    d17_env cpu
    args+=(--check)
else
    d17_allocated
    if [[ "$#" == 0 || "${1:-}" == through ]];then
        scontrol show job -o "$SLURM_JOB_ID"
        exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --cpu-bind=cores bash "$wd/$rel/fit-d17.sh" worker "$through"
    fi
    [[ "$#" == 2 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ ]]
    d17_host
    d17_devices
    d17_env cuda
fi
exec "${py[@]}" train "${args[@]}"
