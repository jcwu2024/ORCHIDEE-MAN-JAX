#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=crstorm
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=01:40:00
#SBATCH --no-requeue
#SBATCH --output=storm-%j.out
#SBATCH --error=storm-%j.err
# One full JAX storm trace and a separate paired year boundary. No parameter variants.
set -euo pipefail
[[ $# == 5 || $# == 6 ]]
mode=$1 rev=$2 label=$3 used=$4 proof=$5
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-renew-7ad17f81/research/compact_physics/renewal/launch.sh
tool=$bin/storm.sh
[[ $used =~ ^[0-9]{1,6}$ && $label =~ ^storm-(test-)?01$ ]]
printf '%s  %s\n' "$(sha256sum "$tool" |cut -d' ' -f1)" "$0" |sha256sum -c --quiet -
if [[ $label == storm-test-01 ]];then
    [[ $proof == free && -z ${SLURM_JOB_ID:-} && $used -le 216000 ]]
else
    pilot=$out/storm-test-01/probe
    [[ $proof =~ ^[a-f0-9]{64}$ && $used -le 204000 && $(cat "$pilot/receipt") == "$proof" ]]
    printf '%s  %s\n' "$proof" "$pilot/run.json"|sha256sum -c --quiet -
    grep -Fq "$rev" "$pilot/run.json"
    grep -q '^verified probe ' storm-test-01/probe.log
fi
if [[ $mode == check ]];then
    [[ -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label ]]
    queue=$(squeue -u liwei -h -o '%Z %o')
    if grep -F "$out" <<<"$queue" |grep -F "$tool" |grep -qF " $label ";then exit 86;fi
    date -Is;sha256sum "$tool" "$bin/"{storm,trace_snow}.py "$bin/../winter/"{native,column,forcing}.py
    exit 0
fi
date -Is; hostname; uptime; free -m;grep Cpus_allowed_list /proc/self/status
if [[ $mode == sample ]]; then
    [[ $(hostname -s) =~ ^ibtest0[1-4]$ && $6 =~ ^[0-9]+$ && $label == storm-test-01 ]]
    cpu=$6 rank=0
    keys=(probe)
    mkdir "$label"
else
    [[ $label == storm-01 && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    [[ $SLURM_JOB_PARTITION == cnall && $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 2 && $SLURM_CPUS_PER_TASK == 1 ]]
    if [[ $mode == run ]]; then
        mkdir "$label"
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        grep -F 'TimeLimit=01:40:00 ' "$label/launch" >/dev/null
        exec srun --nodes=1 --ntasks=2 --ntasks-per-node=2 --cpus-per-task=1 --exact --cpu-bind=cores \
            --kill-on-bad-exit=0 --wait=6000 bash "$tool" worker "$rev" "$label" "$used" "$proof"
    fi
    [[ $mode == worker && $SLURM_PROCID =~ ^[01]$ ]]
    rank=$SLURM_PROCID
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
    if [[ $rank == 0 ]];then keys=(shift089 full-shift089);else keys=(full-snow319);fi
fi
cd "$wp"
set -C
err=0
for key in "${keys[@]}";do
    awk '/MemAvailable/{ok=($2>=16777216)}END{exit !ok}' /proc/meminfo
    log="$out/$label/$key.log"
    function run_arm {
        taskset -c "$cpu" "$py" -B -u -m research.compact_physics.renewal.storm "$1" "$rev" "$label" "$rank" "$used" "$proof" "$key"
    }
    if run_arm run > "$log" 2>&1 && run_arm read >> "$log" 2>&1; then
        tail -3 "$log"
    else
        tail -24 "$log" >&2
        err=1
    fi
done
date -Is
exit "$err"
