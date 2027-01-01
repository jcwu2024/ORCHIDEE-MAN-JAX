#!/bin/bash
#SBATCH --job-name=orchid-d18-check
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=d18-%j.out
#SBATCH --error=d18-%j.err
# One serial series of isolated stages in a single allocation. No fit/resume command.
set -euo pipefail
source research/monthly_coarse_graining/d18/runtime.sh
[[ "$rev18" == r91 ]]
stages=(best replay repair later trace pilot)
if [[ "${1:-}" == check ]];then
    [[ $# == 1 && -z "${SLURM_JOB_ID:-}" && "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    d17_host
    "$rt/../.venvs/orcjax_cpu/bin/python" -I -B "$d18/account.py" check
    # Exercise the exact no-prefix worker exec on the target Bash, with the CPU backend.
    d18_command cpu
    d18_exec check "$out/check-only"
fi
d17_allocated
if [[ "${1:-}" == worker ]];then
    [[ $# == 2 && "$SLURM_STEP_ID" =~ ^[0-9]+$ && " ${stages[*]} " == *" $2 "* ]]
    d18_run cuda 0 "$2" "$rev18-$SLURM_JOB_ID-$2"
fi
[[ $# == 0 && "$SLURM_SUBMIT_DIR" == "$here" ]]
scontrol show job -o "$SLURM_JOB_ID"
d17_host
d17_devices
receipt="$out/$rev18-$SLURM_JOB_ID.stages"
[[ ! -e "$receipt" && ! -L "$receipt" ]]
set -C
printf 'stage\tutc_start\tutc_end\texit\n' > "$receipt"
rc=0
for item in "${stages[@]}";do
    date -u
    echo "D18 start $item"
    begin=$(date +%s)
    status=0
    srun --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --cpu-bind=cores \
        bash "$here/$d18/diagnose.sh" worker "$item" || status=$?
    printf '%s\t%s\t%s\t%s\n' "$item" "$begin" "$(date +%s)" "$status" >> "$receipt"
    echo "D18 closed $item $status"
    if [[ "$status" != 0 ]]; then rc=1;fi
done
exit "$rc"
