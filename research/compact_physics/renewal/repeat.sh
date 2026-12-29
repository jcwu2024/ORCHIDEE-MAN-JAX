#!/usr/bin/env bash
#SBATCH -J crrepeat
#SBATCH -p cnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:20:00
#SBATCH --no-requeue
#SBATCH --output=repeat-%j.out
#SBATCH --error=repeat-%j.err
set -euo pipefail
[[ $# == 3 || $# == 4 ]]
mode=$1 rev=$2 label=$3
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-renew-7ad17f81/research/compact_physics/renewal/launch.sh
tool=$bin/repeat.sh
parent=$rt/outputs/research/compact-thaw-99dea913/follow-full-repeat
for f in "$tool" "$bin/repeat.py" "$parent"/{receipt,run.json,cold.npz,daily.npz,restart.npz}; do
    [[ -f $f && $(readlink -f "$f") == "$f" ]]
done
[[ $label =~ ^(sample|repeat)-[0-9][0-9]$ && ! -e $label && ! -L $label && ! -e $label.log && ! -L $label.log ]]
pin=8fb93fb08761bcaf52929bdf9d0ced0ecadb5351a5615726721fed1b003288fc
[[ $(cat "$parent/receipt") == "$pin" ]]
printf '%s  %s\n' "$pin" "$parent/run.json" \
    4bce5dbb1aaab2b60e5027fcf7265e8d42738f33f912228df3b17ed4355dd058 "$parent/restart.npz" \
    3ba088983ac2a38663ebebb3ecec952409caa563ea6a3ae1d4e20e4d65d3554d "$parent/daily.npz" \
    cce5445ed79e8a9600928981b1cd5d6241429917c43cf25221f4193a207ad324 "$parent/cold.npz" \
    "$(sha256sum "$tool" | cut -d' ' -f1)" "$0" | sha256sum -c --quiet -
if [[ $mode == check ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ! -e $label-claim ]]
    dirs=$(squeue -h -u "$USER" -o "%Z")
    if grep -Fqx "$out" <<<"$dirs"; then exit 96; fi
    sha256sum "$tool" "$bin"/{launch.sh,repeat.py} "$bin/../winter/chain.py" "$parent/run.json"
    exit 0
fi
date -Is; hostname; uptime; free -m; grep Cpus_allowed_list /proc/self/status
if [[ $mode == sample ]]; then
    [[ -z ${SLURM_JOB_ID:-} && $(hostname -s) =~ ^ibtest0[1-4]$ && $label == sample-* && $4 =~ ^[0-9]+$ ]]
    cpu=$4
    scope=sample
else
    [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    [[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 1 && $SLURM_CPUS_PER_TASK == 1 && $label == repeat-* ]]
    if [[ $mode == run ]]; then
        awk '/MemAvailable/{ok=($2 >= 16777216)} END{exit !ok}' /proc/meminfo
        mkdir "$label-claim"
        export WINTER_END=$(($(date +%s) + 8320))
        if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ && $SLURM_JOB_END_TIME -lt $WINTER_END ]]; then
            export WINTER_END=$SLURM_JOB_END_TIME
        fi
        exec srun --nodes=1 --ntasks=1 --cpus-per-task=1 --exact --cpu-bind=cores --kill-on-bad-exit=0 --wait=8400 \
            bash "$tool" worker "$rev" "$label"
    fi
    [[ $mode == worker && $SLURM_PROCID == 0 && $WINTER_END =~ ^[0-9]+$ ]]
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
    scope=annual
fi
cd "$wp"
cmd=(taskset -c "$cpu" "$py" -B -u -m research.compact_physics.renewal.repeat "$scope" "$rev" "$label")
set -C
if "${cmd[@]}" measure > "$out/$label.log" 2>&1 && "${cmd[@]}" read >> "$out/$label.log" 2>&1; then
    printf 'verified %s %s\n' "$label" "$(cat "$out/$label/receipt")"
    tail -2 "$out/$label.log"
else
    tail -25 "$out/$label.log" >&2
    exit 1
fi
date -Is
