#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=cuphys-read
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=roll-%j.out
#SBATCH --error=roll-%j.err
# Authenticate each sealed file and the producer. No integration or checkpoint mutation.
set -euo pipefail
[[ $# == 4 || $# == 5 ]]
mode=$1 rev=$2 label=$3 pin=$4 physical_run=1
[[ $rev =~ ^[a-f0-9]{40}$ && $label =~ ^roll-(sample|all)-[0-9]{2}$ && $pin =~ ^[a-f0-9]{64}$ ]]
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-unified-54eef0c6-${rev:0:12}/research/compact_physics/physical/launch.sh
tool=$bin/harvest.sh
[[ $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$tool"|cut -d' ' -f1)" ]]
manifest=$rt/transfer/$tag/$label.json
[[ $(readlink -f "$manifest") == "$manifest" && -f $manifest && ! -e $label && ! -L $label ]]
printf '%s  %s\n' "$pin" "$manifest"|sha256sum -c -
date -Is; hostname; uptime; free -m; grep Cpus_allowed_list /proc/self/status
if [[ $label == roll-sample-* ]];then
    [[ $mode == sample && $# == 5 && $5 =~ ^[0-9]+$ && $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} ]]
    cpu=$5
else
    [[ $# == 4 ]]
    if [[ $mode == check ]];then
        [[ -z ${SLURM_JOB_ID:-} ]]
        q=$(squeue -h -u liwei -o '%j %Z')
        if grep -F -e cuphys-669 -e cuphys-read <<<"$q";then exit 79;fi
        sha256sum "$tool" "$bin/harvest.py"
        cat "$manifest"
        exit 0
    fi
    [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} && $SLURM_JOB_PARTITION == cnall ]]
    [[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 1 && $SLURM_CPUS_PER_TASK == 1 ]]
    if [[ $mode == run ]];then
        line=$(scontrol show job "$SLURM_JOB_ID" -o)
        grep -F 'TimeLimit=00:40:00 ' <<<"$line"
        exec srun -N1 -n1 -c1 --exact --cpu-bind=cores --wait=2400 bash "$tool" worker "$rev" "$label" "$pin"
    fi
    [[ $mode == worker && $SLURM_PROCID == 0 ]]
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
fi
awk '/MemAvailable/{ok=($2>=6*1048576)}END{exit !ok}' /proc/meminfo
cd "$wp"
set -C
log="$out/$label.log"
: > "$log"
for action in run read; do
    if ! taskset -c "$cpu" "$py" -B -u -m research.compact_physics.physical.harvest "$action" "$rev" "$label" "$pin" >> "$log" 2>&1;then
        tail -24 "$log" |cut -c1-220 >&2
        exit 1
    fi
done
tail -4 "$log"|cut -c1-240
sha256sum "$out/$label/verified.json"
date -Is
