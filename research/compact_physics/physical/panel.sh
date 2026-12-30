#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=cuphys-669
#SBATCH --nodes=6
#SBATCH --ntasks=24
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --time=05:40:00
#SBATCH --no-requeue
#SBATCH --output=physics-%j.out
#SBATCH --error=physics-%j.err
set -euo pipefail
[[ $# == 4 || $# == 5 ]]
mode=$1 rev=$2 label=$3 proof=$4
[[ $rev =~ ^[a-f0-9]{40}$ && $label =~ ^(pilot|panel)-[0-9]{2}$ ]]
physical_run=1
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-unified-54eef0c6-${rev:0:12}/research/compact_physics/physical/launch.sh
tool=$bin/panel.sh
[[ $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$tool"|cut -d' ' -f1)" ]]
date -Is; hostname; uptime; free -m; grep Cpus_allowed_list /proc/self/status
if [[ $label == pilot-* ]];then
    [[ $mode == sample && $# == 5 && $proof == - && $5 =~ ^[0-9]+$ && $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} ]]
    cpu=$5 rank=0
    mkdir "$label"
    mkdir "$label"/{train,dev,test}
else
    [[ $# == 4 && $proof =~ ^pilot-[0-9]{2}:[0-9a-f]{64}$ ]]
    completed=$out/${proof%:*}/read-0.json
    [[ $(readlink -f "$completed") == "$completed" && -f $completed ]]
    printf '%s  %s\n' "${proof#*:}" "$completed" |sha256sum -c -
    for term in "\"code\":\"$rev\"" '"ok":true' '"pilot":true' '"release":false' '"keys":["141.0-075.0","319.0-057.0","249.0-113.0"]';do grep -Fq "$term" "$completed";done
    if [[ $label == panel-01 ]];then
        ranks=24 seconds=20400 per_node=4 held=23400
    else
        meta=$out/restore-$label.json
        [[ ${RESTORE_PIN:-} =~ ^[a-f0-9]{64}$ && $(readlink -f "$meta") == "$meta" && -f $meta ]]
        printf '%s  %s\n' "$RESTORE_PIN" "$meta" |sha256sum -c -
        read -r ranks seconds per_node held < <(python3 -B -c '
import sys,json
m=json.load(open(sys.argv[1]))
assert m["version"]==sys.argv[2] and m["proof"]==sys.argv[3]
print(m["ranks"],m["seconds"],m["per_node"],m["used"])' "$meta" "$rev" "$proof")
    fi
    [[ $ranks =~ ^[0-9]+$ && $seconds =~ ^[0-9]+$ && $per_node =~ ^[1-4]$ && $held =~ ^[0-9]+$ ]]
    (( ranks>0 && ranks<=24 && ranks%per_node==0 && seconds>=300 && seconds<=20400 && held+ranks*seconds<=576000 ))
    nodes=$((ranks/per_node))
    if [[ $mode == check ]]; then
        [[ -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label && ! -e .$label-submit ]]
        q=$(squeue -h -u liwei -o '%j %Z %o')
        if grep -F cuphys-669 <<<"$q";then exit 87;fi
        sha256sum "$tool" "$bin"/{core,station,panel,windows,water,packets}.py
        printf 'nodes %s ranks %s seconds %s held %s\n' "$nodes" "$ranks" "$seconds" "$held"
        exit 0
    fi
    [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} && $SLURM_JOB_PARTITION == cnall ]]
    [[ $SLURM_JOB_NUM_NODES == "$nodes" && $SLURM_NTASKS == "$ranks" && $SLURM_CPUS_PER_TASK == 1 ]]
    if [[ $mode == run ]];then
        mkdir "$label"
        mkdir "$label"/{train,dev,test}
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        limit=$(printf '%02d:%02d:%02d' $((seconds/3600)) $((seconds/60%60)) $((seconds%60)))
        grep -F "TimeLimit=$limit " "$label/launch" >/dev/null
        export COLUMN_SECONDS="$seconds" COLUMN_END=$(($(date +%s)+seconds-120))
        if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]] && ((SLURM_JOB_END_TIME<COLUMN_END));then
            export COLUMN_END=$((SLURM_JOB_END_TIME-120))
        fi
        exec srun --nodes="$nodes" --ntasks="$ranks" --ntasks-per-node="$per_node" --cpus-per-task=1 --exact --cpu-bind=cores \
            --kill-on-bad-exit=0 --wait="$seconds" bash "$tool" worker "$rev" "$label" "$proof"
    fi
    [[ $mode == worker && $SLURM_PROCID =~ ^[0-9]+$ && $COLUMN_END =~ ^[0-9]+$ ]]
    rank=$SLURM_PROCID
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
    awk -v n="$per_node" '/MemAvailable/{ok=($2>=(n*10+4)*1048576)}END{exit !ok}' /proc/meminfo
fi
[[ $(readlink -f "$out/$label") == "$out/$label" ]]
cd "$wp"
log=$out/$label/worker-$rank.log
set -C
column_rank() {
    taskset -c "$cpu" "$py" -B -u -m research.compact_physics.physical.panel "$1" "$rev" "$label" "$proof"
}
if column_rank run > "$log" 2>&1 && column_rank read >> "$log" 2>&1; then
    tail -3 "$log"|cut -c1-200
else
    tail -25 "$log"|cut -c1-230 >&2
    exit 1
fi
date -Is
