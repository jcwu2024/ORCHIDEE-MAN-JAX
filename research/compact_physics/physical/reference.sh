#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=cuphys-pair
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=03:15:00
#SBATCH --no-requeue
#SBATCH --output=pair-%j.out
#SBATCH --error=pair-%j.err
set -euo pipefail
[[ $# == 5 || $# == 6 ]]
mode=$1 rev=$2 label=$3 pilot=$4 proof=$5
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-unified-54eef0c6/research/compact_physics/physical/launch.sh
tool=$bin/reference.sh
[[ $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$tool"|cut -d' ' -f1)" ]]
prior=$rt/outputs/research/compact-water-a341f226/nine-01/train
printf '%s  %s\n' 0e6c22a5ac0a7c349a4e5072cd14695078b3388252f175095e4ea9b24276f92e "$prior/181.0-097.0/run.json" \
    9d7eff1484611f9d0c9ec6fa32213f02ed5598b0b35eac375e837f5907a20af8 "$prior/185.0-097.0/run.json" |sha256sum -c -
date -Is; hostname; uptime; free -m
if [[ $mode == sample ]];then
    [[ $# == 6 && $6 =~ ^[0-9]+$ && $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} ]]
    [[ $label =~ ^prefix-[0-9]{2}$ && $pilot == - && $proof == - ]]
    cpu=$6 rank=0 need=1
    mkdir "$label"
else
    [[ $# == 5 && $label == paired-01 && $pilot =~ ^prefix-[0-9]{2}$ && $proof =~ ^[0-9a-f]{64}$ ]]
    [[ $(readlink -f "$pilot/read-0.json") == "$out/$pilot/read-0.json" ]]
    grep -Fq "\"code\":\"$rev\"" "$pilot/read-0.json"
    grep -Fq "\"pin\":\"$proof\"" "$pilot/read-0.json"
    printf '%s  %s\n' "$proof" "$pilot/181.0-097.0/run.json" |sha256sum -c -
    if [[ $mode == check ]];then
        [[ -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label && ! -e .paired-submit ]]
        queue=$(squeue -u liwei -h -o '%j %Z %o')
        if grep -F "cuphys-pair" <<<"$queue";then exit 86;fi
        sha256sum "$tool" "$bin"/{inputs.py,launch.sh,reference.py} "$pilot/read-0.json"
        exit 0
    fi
    [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    [[ $SLURM_NTASKS == 2 && $SLURM_CPUS_PER_TASK == 1 && $SLURM_JOB_NUM_NODES == 1 ]]
    if [[ $mode == run ]]; then
        mkdir "$label"
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        grep -F 'TimeLimit=03:15:00 ' "$label/launch" >/dev/null
        export PAIR_END=$(($(date +%s)+11700-65))
        if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]] && ((SLURM_JOB_END_TIME<PAIR_END));then
            export PAIR_END=$((SLURM_JOB_END_TIME-60))
        fi
        exec srun --nodes=1 --ntasks=2 --ntasks-per-node=2 --cpus-per-task=1 --exact --cpu-bind=cores \
            --kill-on-bad-exit=0 --wait=11700 bash "$tool" worker "$rev" "$label" "$pilot" "$proof"
    fi
    [[ $mode == worker && $SLURM_PROCID =~ ^[01]$ ]]
    need=2 rank=$SLURM_PROCID
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
fi
[[ $(readlink -f "$out/$label") == "$out/$label" ]]
awk -v n="$need" '/MemAvailable/{ok=($2>=(4+n*14)*1048576)}END{exit !ok}' /proc/meminfo
bind=(taskset -c "$cpu")
if [[ $(awk '/Mems_allowed_list/{print $2}' /proc/self/status) == 0-1 ]] && command -v numactl >/dev/null;then
    bind+=(numactl --preferred="$rank")
fi
cd "$wp"
set -C
log=$out/$label/worker-$rank.log
run_reference() {
    "${bind[@]}" "$py" -B -u -m research.compact_physics.physical.reference "$1" "$rev" "$label" "$pilot" "$proof"
}
if run_reference run >"$log" 2>&1 && run_reference read >>"$log" 2>&1;then
    tail -4 "$log"|cut -b1-240
else
    tail -25 "$log"|cut -b1-240 >&2
    exit 1
fi
date -Is
