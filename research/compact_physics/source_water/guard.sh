#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=cwguard
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=01:35:00
#SBATCH --no-requeue
#SBATCH --output=guard-%j.out
#SBATCH --error=guard-%j.err
set -euo pipefail
[[ $# == 6 || $# == 7 ]]
mode=$1 rev=$2 seq=$3 script=$4 pilot=$5 proof=$6
[[ $rev == 21f8b010c6aaecdc2f91222a789e3af35c25bf24 && $seq =~ ^[0-9]{2}$ && $script =~ ^[0-9a-f]{64}$ ]]
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-water-a341f226/research/compact_physics/source_water/launch.sh
unit=$rt/transfer/$tag/guard-$seq
tool=$unit/guard.sh
for path in "$unit"/{guard.sh,guard.py,contract.py}; do
    [[ -f $path && $(readlink -f "$path") == "$path" ]]
done
[[ $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$tool"|cut -d' ' -f1)" ]]
printf '%s  %s\n' "$script" "$unit/guard.py" 8d76074073f064d780d6306cd9f8ae17404c415abfd0ba66da441174efe19ae9 "$unit/contract.py" | sha256sum -c -
[[ $pilot == "sentinel-$seq" ]]
date -Is;hostname
if [[ $mode == pilot ]];then
    [[ $proof == - ]]
    label=$pilot
else
    label=guard-$seq
    [[ $proof =~ ^[a-f0-9]{64}$ && $(readlink -f "$pilot/read-0.json") == "$out/$pilot/read-0.json" ]]
    printf '%s  %s\n' "$proof" "$pilot/read-0.json" | sha256sum -c -
    grep -Fq "\"script\":\"$script\"" "$pilot/read-0.json"
    if [[ $mode == check ]];then
        [[ -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label ]]
        queue=$(squeue -u liwei -h -o '%i %j %Z %o')
        if grep -F "$out" <<<"$queue";then exit 86;fi
        sha256sum "$unit"/* "$pilot/read-0.json"
        exit 0
    fi
fi
if [[ $mode == pilot || $mode == precheck ]];then
    [[ $# == 7 && $7 =~ ^[0-9]+$ && $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} ]]
    cpu=$7 rank=0 need=1
    if [[ $mode == pilot ]]; then mkdir "$label";mkdir "$label"/{train,test};fi
else
    [[ $# == 6 && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    [[ $SLURM_NTASKS == 2 && $SLURM_CPUS_PER_TASK == 1 && $SLURM_JOB_NUM_NODES == 1 ]]
    if [[ $mode == run ]]; then
        mkdir "$label";mkdir "$label"/{train,test}
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        grep -F 'TimeLimit=01:35:00 ' "$label/launch" >/dev/null
        export GUARD_END=$(($(date +%s)+5700-65))
        if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]] && ((SLURM_JOB_END_TIME<GUARD_END));then
            export GUARD_END=$((SLURM_JOB_END_TIME-60))
        fi
        exec srun --nodes=1 --ntasks=2 --ntasks-per-node=2 --cpus-per-task=1 --exact --cpu-bind=cores \
            --kill-on-bad-exit=0 --wait=5700 bash "$tool" worker "$rev" "$seq" "$script" "$pilot" "$proof"
    fi
    [[ $mode == worker && $SLURM_PROCID =~ ^[01]$ ]]
    need=2 rank=$SLURM_PROCID
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
fi
free -m
awk -v n="$need" '/MemAvailable/{ok=($2>=(5+n*10)*1048576)}END{exit !ok}' /proc/meminfo
bind=(taskset -c "$cpu")
if [[ $(awk '/Mems_allowed_list/{print $2}' /proc/self/status) == 0-1 ]] && command -v numactl >/dev/null;then
    bind+=(numactl --preferred="$rank")
fi
cd "$wp"
invoke() {
    "${bind[@]}" "$py" -B -u -c '
import sys
from research.compact_physics import source_water
source_water.__path__.insert(0,sys.argv[1])
from research.compact_physics.source_water import guard
guard.main(*sys.argv[2:])' "$unit" "$label" "$1" "$pilot" "$proof"
}
if [[ $mode == precheck ]];then invoke precheck;exit 0;fi
[[ $(readlink -f "$out/$label") == "$out/$label" ]]
set -C
log=$out/$label/worker-$rank.log
if invoke run >"$log" 2>&1 && invoke read >>"$log" 2>&1;then
    tail -4 "$log"|cut -b1-240
else
    tail -22 "$log"|cut -b1-240 >&2
    exit 1
fi
date -Is
