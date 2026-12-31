#!/bin/bash
#SBATCH --job-name=orchid-d17-loss
#SBATCH --partition=cnall
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=00:44:00
#SBATCH --no-requeue
#SBATCH --output=d17-loss-%j.out
#SBATCH --error=d17-loss-%j.err
# TRAINING-SET STATISTICS ONLY. No fit directory, optimization or validation.
# "pilot CORE" is limited to eight training windows. Full run needs a separate grant.
set -euo pipefail
source research/monthly_coarse_graining/d17/runtime.sh
[[ ! -e "$out/fit-01" ]]
if [[ "${1:-}" == pilot ]]; then
    [[ "$#" == 2 && "$2" =~ ^[0-9]{1,3}$ && -z "${SLURM_JOB_ID:-}" && "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    d17_host
    d17_env cpu
    tag="loss-mini-$rev"
    mkdir "$out/$tag"
    exec timeout -k 15s 480s taskset -c "$2" "${py[@]}" loss_compare pilot 0 "$tag"
fi
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "$SLURM_JOB_PARTITION" == cnall && "$SLURM_JOB_NUM_NODES" == 1 ]]
[[ "$SLURM_CPUS_PER_TASK" == 1 && "$SLURM_CPUS_ON_NODE" -le 4 && -z "${SLURM_ARRAY_TASK_ID:-}" && "${SLURM_RESTART_COUNT:-0}" == 0 ]]
tag="loss-targets-$SLURM_JOB_ID"
if [[ "$#" == 0 ]];then
    [[ "$SLURM_NTASKS" == 4 ]]
    d17_host
    scontrol show job -o "$SLURM_JOB_ID"
    mkdir "$out/$tag"
    for phase in stats merge compare finish; do
        count=4
        if [[ "$phase" == merge || "$phase" == finish ]];then count=1;fi
        srun --exact --kill-on-bad-exit=1 --nodes=1 --ntasks="$count" --cpus-per-task=1 --cpu-bind=cores bash "$wd/$rel/loss-d17.sh" "$phase"
    done
    test -s "$out/$tag/comparison.sha256"
    exit 0
fi
[[ "$#" == 1 && "$1" =~ ^(stats|merge|compare|finish)$ && "$SLURM_STEP_ID" =~ ^[0-9]+$ && "$SLURM_PROCID" =~ ^[0-3]$ ]]
d17_env cpu
exec "${py[@]}" loss_compare "$1" "$SLURM_PROCID" "$tag"
