#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=crcases
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=cases-%j.out
#SBATCH --error=cases-%j.err
# Default = probes. Panel overrides nodes, tasks and wall time, not the per-node cap.
set -euo pipefail
[[ $# == 3 || $# == 4 || $# == 5 || $# == 6 ]]
mode=$1 rev=$2 label=$3
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-renew-7ad17f81/research/compact_physics/renewal/launch.sh
tool=$bin/campaign.sh
if [[ $label == storm-01 || $label == storm-test-01 ]]; then
    # The diagnostic subroutine is sourced in the same pinned launch environment.
    [[ $# == 5 || $# == 6 ]]
    [[ $(readlink -f "$bin/storm.sh") == "$bin/storm.sh" && -f $bin/storm.sh ]]
    source "$bin/storm.sh"
    exit 89  # Dispatch always exits or execs.
fi
[[ $# == 3 || $# == 4 ]]
[[ $label =~ ^(pilot|probes|panel)-[0-9][0-9]$ ]]
ticket=$out/ticket-$label.json
for path in "$tool" "$ticket" "$ticket.sha256" "$bin/roster.txt"; do
    [[ -f $path && $(readlink -f "$path") == "$path" ]]
done
token=$(cat "$ticket.sha256")
[[ $token =~ ^[0-9a-f]{64}$ ]]
printf '%s  %s\n' "$token" "$ticket" "$(sha256sum "$tool"|cut -d' ' -f1)" "$0" \
    fa4eec45a08a8127b67d51ebbcfc33230b5a9554652b29522861fa7dd13c95ae "$bin/roster.txt" |sha256sum -c --quiet -
# Read only public scheduling metadata in the batch shell.
read -r ranks seconds per_node checksum < <(python3 -B -c '
import json,sys
p=json.load(open(sys.argv[1]))
assert p["code"]==sys.argv[2] and p["label"]==sys.argv[3] and not p["release"]
print(p["ranks"],p["seconds"],p["per_node"],p["preflight"] or "free")' "$ticket" "$rev" "$label")
[[ $ranks =~ ^[12348]$ && $per_node =~ ^[1234]$ && $seconds =~ ^[0-9]+$ ]]
(( per_node <= ranks && ranks % per_node == 0 && seconds <= 14400 ))
nodes=$((ranks / per_node))
if [[ $label == pilot-* ]]; then
    [[ $checksum == free && $ranks == 1 && $seconds == 900 ]]
else
    [[ $checksum =~ ^[0-9a-f]{64}$ && ! -L $out/proof-$label.json ]]
    printf '%s  %s\n' "$checksum" "$out/proof-$label.json" |sha256sum -c --quiet -
fi
if [[ $mode == check ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label ]]
    running=$(squeue -u liwei -h -o '%Z %o')
    if grep -F "$out" <<<"$running" |grep -qF "$label";then exit 86;fi
    date -Is; sha256sum "$tool" "$ticket"
    printf 'ranks %s time %s nodes %s\n' "$ranks" "$seconds" "$nodes"
    exit 0
fi
date -Is;hostname;uptime;free -m;grep Cpus_allowed_list /proc/self/status
if [[ $mode == verify || $mode == pilot ]];then
    [[ -z ${SLURM_JOB_ID:-} && $(hostname -s) =~ ^ibtest0[1-4]$ && $4 =~ ^[0-9]+$ ]]
    cpu=$4
    rank=0
    if [[ $mode == verify ]]; then
        cd "$wp"
        exec taskset -c "$cpu" "$py" -B -u -m research.compact_physics.renewal.campaign verify "$rev" "$label" "$token"
    fi
    [[ $label == pilot-* ]]
    mkdir "$label"
    mkdir "$label"/{train,dev,test}
else
    [[ $label != pilot-* && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    [[ $SLURM_JOB_PARTITION == cnall && $SLURM_JOB_NUM_NODES == "$nodes" && $SLURM_NTASKS == "$ranks" && $SLURM_CPUS_PER_TASK == 1 ]]
    if [[ $mode == run ]]; then
        mkdir "$label"
        mkdir "$label"/{train,dev,test}
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        limit=$(printf '%02d:%02d:%02d' "$((seconds/3600))" "$((seconds/60%60))" "$((seconds%60))")
        grep -F "TimeLimit=$limit " "$label/launch" >/dev/null
        export RENEW_END=$(($(date +%s)+seconds-65))
        if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]] && (( SLURM_JOB_END_TIME < RENEW_END )); then
            export RENEW_END=$((SLURM_JOB_END_TIME-60))
        fi
        exec srun --nodes="$nodes" --ntasks="$ranks" --ntasks-per-node="$per_node" --cpus-per-task=1 --exact \
            --cpu-bind=cores --kill-on-bad-exit=0 --wait="$seconds" bash "$tool" worker "$rev" "$label"
    fi
    [[ $mode == worker && $SLURM_PROCID =~ ^[0-7]$ && $RENEW_END =~ ^[0-9]+$ ]]
    rank=$SLURM_PROCID
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
    awk -v n="$per_node" '/MemAvailable/{ok=($2>=n*6291456)}END{exit !ok}' /proc/meminfo
fi
log=$out/$label/worker-$rank.log
cd "$wp"
set -C
function execute_rank {
    taskset -c "$cpu" "$py" -B -u -m research.compact_physics.renewal.campaign "$1" "$rev" "$label" "$token"
}
if execute_rank run > "$log" 2>&1 && execute_rank read >> "$log" 2>&1; then
    tail -3 "$log"
else
    tail -24 "$log" >&2
    exit 1
fi
date -Is
