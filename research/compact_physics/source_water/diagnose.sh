#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=cwsoil
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=01:10:00
#SBATCH --no-requeue
#SBATCH --output=diag-%j.out
#SBATCH --error=diag-%j.err
set -euo pipefail
[[ $# == 6 || $# == 7 ]]
mode=$1 rev=$2 tag_id=$3 code=$4 pilot=$5 pin=$6
[[ $rev == 21f8b010c6aaecdc2f91222a789e3af35c25bf24 && $tag_id =~ ^[0-9]{2}$ && $code =~ ^[0-9a-f]{64}$ ]]
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-water-a341f226/research/compact_physics/source_water/launch.sh
unit=$rt/transfer/$tag/thermal-$tag_id
script=$unit/diagnose.sh
[[ $(readlink -f "$script") == "$script" && $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$script"|cut -d' ' -f1)" ]]
[[ $(readlink -f "$unit/thermal.py") == "$unit/thermal.py" ]]
printf '%s  %s\n' "$code" "$unit/thermal.py" | sha256sum -c -
[[ $pilot =~ ^diag-[0-9]{2}$ ]]
date -Is;hostname
if [[ $mode == pilot ]];then
    [[ $pin == - && $# == 7 && $7 =~ ^[0-9]+$ && $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} ]]
    label=$pilot
    cpu=$7 rank=0 need=1
    mkdir "$label"
else
    label=thermal-$tag_id
    [[ $# == 6 && $pin =~ ^[a-f0-9]{64}$ && $(readlink -f "$pilot/checked") == "$out/$pilot/checked" ]]
    [[ $(cat "$pilot/checked") == "$pin" && $(cat "$pilot/leaf221/receipt") == "$pin" ]]
    printf '%s  %s\n' "$pin" "$pilot/leaf221/run.json" | sha256sum -c -
    grep -Fq "\"script\":\"$code\"" "$pilot/leaf221/run.json"
    if [[ $mode == check ]]; then
        [[ -z ${SLURM_JOB_ID:-} && ! -e "$label" && ! -L "$label" ]]
        q=$(squeue -u liwei -h -o '%j %Z %o')
        if grep -F "$unit/" <<<"$q";then exit 77;fi
        sha256sum "$script" "$unit/thermal.py" "$pilot/leaf221/run.json"
        exit 0
    fi
    [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    [[ $SLURM_NTASKS == 2 && $SLURM_CPUS_PER_TASK == 1 && $SLURM_JOB_NUM_NODES == 1 ]]
    if [[ $mode == run ]]; then
        mkdir "$label"
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        grep -F 'TimeLimit=01:10:00 ' "$label/launch" >/dev/null
        exec srun --nodes=1 --ntasks=2 --ntasks-per-node=2 --cpus-per-task=1 --exact --cpu-bind=cores \
            --kill-on-bad-exit=0 --wait=4200 bash "$script" worker "$rev" "$tag_id" "$code" "$pilot" "$pin"
    fi
    [[ $mode == worker && $SLURM_PROCID =~ ^[01]$ ]]
    need=2 rank=$SLURM_PROCID
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
fi
free -m
awk -v n="$need" '/MemAvailable/{ok=($2>=(5+n*15)*1048576)}END{exit !ok}' /proc/meminfo
[[ $(readlink -f "$label") == "$out/$label" ]]
bind=(taskset -c "$cpu")
if [[ $(awk '/Mems_allowed_list/{print $2}' /proc/self/status) == 0-1 ]] && command -v numactl >/dev/null;then
    bind+=(numactl --preferred="$rank")
fi
cd "$wp"
runner() { "${bind[@]}" "$py" -B -u "$unit/thermal.py" "$label" "$1"; }
set -C
log=$out/$label/worker-$rank.log
if runner run >"$log" 2>&1 && runner read >>"$log" 2>&1;then
    tail -4 "$log"|cut -b1-225
else
    tail -22 "$log"|cut -b1-240 >&2
    exit 1
fi
if [[ $mode == pilot ]];then cat "$out/$label/leaf221/receipt" > "$out/$label/checked"; fi
date -Is
