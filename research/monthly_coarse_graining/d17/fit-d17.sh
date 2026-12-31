#!/bin/bash
#SBATCH --job-name=orchid-d17-fit
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=03:59:00
#SBATCH --no-requeue
#SBATCH --output=d17-fit-%j.out
#SBATCH --error=d17-fit-%j.err
# One separately authorized D17 epoch, from a fresh seed or its own sealed prefix.
# With no allocation, "check" only inspects dependencies on a free CPU test host.
set -euo pipefail
source research/monthly_coarse_graining/d17/runtime.sh
target=$out/fit-01
[[ ! -L "$target" ]]
args=("$target" --batch 16 --evaluation-batch 16 --readers 2 --replay nested --through-epoch 1)
if [[ "${1:-}" == check ]];then
    [[ "$#" == 1 && -z "${SLURM_JOB_ID:-}" && "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    d17_host
    d17_env cpu
    args+=(--check)
else
    d17_allocated
    if [[ "$#" == 0 ]];then
        scontrol show job -o "$SLURM_JOB_ID"
        exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --cpu-bind=cores bash "$wd/$rel/fit-d17.sh" worker
    fi
    [[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ ]]
    d17_host
    d17_devices
    d17_env cuda
fi
exec "${py[@]}" train "${args[@]}"
