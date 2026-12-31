#!/bin/bash
#SBATCH --job-name=orchid-d17-speed
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:44:00
#SBATCH --no-requeue
#SBATCH --output=d17-speed-%j.out
#SBATCH --error=d17-speed-%j.err
# One sequential diagnostic if separately authorized. No production checkpoint.
set -euo pipefail
source research/monthly_coarse_graining/d17/runtime.sh
control=$out/speed-$rev-cpu
if [[ "${1:-}" == check || "${1:-}" == cpu ]];then
    [[ "$#" == 1 && -z "${SLURM_JOB_ID:-}" && "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    d17_host
    d17_env cpu
    args=("$1" "$control" --started "$(date +%s.%N)")
    if [[ "$1" == check && -s "$control/trial.sha256" ]];then args+=(--control "$control");fi
    exec timeout -k 15s 380s taskset -c 18,19 "${py[@]}" throughput "${args[@]}"
fi
[[ -s "$control/trial.sha256" && -s "$control/proof.npz" && ! -L "$control" ]]
if [[ "${1:-}" == free ]];then
    [[ "$#" == 2 && -z "${SLURM_JOB_ID:-}" && "$(hostname -s)" =~ ^(ibc13b02n04|gln01)$ ]]
    [[ "$2" =~ ^(16-nested|32-nested|32-segment73|64-nested)$ ]]
    d17_host
    d17_idle
    d17_env cuda
    dest=$out/speed-$rev-free-$2
    [[ ! -e "$dest" && ! -L "$dest" ]]
    exec timeout -k 15s 540s taskset -c 18,19 "${py[@]}" throughput "$2" "$dest" --control "$control" \
        --started "$(date +%s.%N)" --until "$(( $(date +%s) + 520 ))"
fi
d17_allocated
if [[ "$#" == 0 ]];then
    scontrol show job -o "$SLURM_JOB_ID"
    export D17_END=$(( $(date +%s) + 2530 ))
    exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --cpu-bind=cores bash "$wd/$rel/bench-d17.sh" worker
fi
[[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ && "$D17_END" =~ ^[0-9]+$ ]]
d17_host
d17_devices
d17_env cuda
for config in 16-nested 32-nested 32-segment73 64-nested;do
    seconds=$(( D17_END - $(date +%s) ))
    if ((seconds<380));then echo 'time reserve, incomplete diagnostic';exit 76;fi
    target=$out/speed-$rev-$SLURM_JOB_ID-$config
    [[ ! -e "$target" && ! -L "$target" ]]
    timeout -k 15s "${seconds}s" "${py[@]}" throughput "$config" "$target" --control "$control" \
        --started "$(date +%s.%N)" --until "$D17_END"
    [[ -s "$target/trial.sha256" ]]
done
