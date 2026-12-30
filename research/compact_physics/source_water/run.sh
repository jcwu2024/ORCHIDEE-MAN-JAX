#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=cwwater
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=02:45:00
#SBATCH --no-requeue
#SBATCH --output=water-%j.out
#SBATCH --error=water-%j.err
set -euo pipefail
[[ $# == 5 || $# == 6 ]]
mode=$1 rev=$2 label=$3 pilot=$4 proof=$5
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-water-a341f226/research/compact_physics/source_water/launch.sh
tool=$bin/run.sh
[[ $(readlink -f "$tool") == "$tool" && $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$tool"|cut -d' ' -f1)" ]]
if [[ $label =~ ^pilot-[0-9]{2}$ ]]; then
    [[ $pilot == - && $proof == - && $mode != run && $mode != worker ]]
else
    [[ $label == nine-01 && $pilot =~ ^pilot-[0-9]{2}$ && $proof =~ ^[a-f0-9]{64}$ ]]
    [[ $(readlink -f "$pilot/rank-0/read.json") == "$out/$pilot/rank-0/read.json" ]]
    printf '%s  %s\n' "$proof" "$pilot/rank-0/read.json" | sha256sum -c --quiet -
fi
if [[ $mode == check ]];then
    [[ -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label && $# == 5 ]]
    queue=$(squeue -u liwei -h -o '%Z %o')
    if grep -F "$out" <<<"$queue";then exit 86;fi
    date -Is; sha256sum "$tool" "$bin/launch.sh"; echo "$rev $label $proof"
    exit 0
fi
date -Is;hostname;uptime;free -m;grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
if [[ $mode == pilot || $mode == verify || $mode == reread ]];then
    [[ -z ${SLURM_JOB_ID:-} && $(hostname -s) =~ ^ibtest0[1-4]$ && $6 =~ ^[0-9]+$ ]]
    cpu=$6 rank=0 need=1
    if [[ $mode == pilot ]];then
        [[ $label == pilot-* ]]
        mkdir "$label"; mkdir "$label"/{train,test}
    fi
else
    [[ $label == nine-01 && $# == 5 && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    [[ $SLURM_JOB_PARTITION == cnall && $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 2 && $SLURM_CPUS_PER_TASK == 1 ]]
    if [[ $mode == run ]];then
        mkdir "$label"; mkdir "$label"/{train,test}
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        grep -F 'TimeLimit=02:45:00 ' "$label/launch" >/dev/null
        export WATER_END=$(($(date +%s)+9900-65))
        if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]] && ((SLURM_JOB_END_TIME < WATER_END));then
            export WATER_END=$((SLURM_JOB_END_TIME-60))
        fi
        exec srun --nodes=1 --ntasks=2 --ntasks-per-node=2 --cpus-per-task=1 --exact \
          --cpu-bind=cores --kill-on-bad-exit=0 --wait=9900 bash "$tool" worker "$rev" "$label" "$pilot" "$proof"
    fi
    [[ $mode == worker && $SLURM_PROCID =~ ^[01]$ && $WATER_END =~ ^[0-9]+$ ]]
    rank=$SLURM_PROCID need=2
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
fi
awk -v n="$need" '/MemAvailable/{ok=($2>=(4+n*9)*1048576)}END{exit !ok}' /proc/meminfo
bind=(taskset -c "$cpu")
if [[ $(awk '/Mems_allowed_list/{print $2}' /proc/self/status) == 0-1 ]] && command -v numactl >/dev/null; then
    headroom() {
        awk '$3=="MemFree:"{f=$4} $3=="FilePages:"{p=$4} $3=="Shmem:"{s=$4} END{printf "%.0f\n",f+p-s}' "/sys/devices/system/node/node$1/meminfo"
    }
    a=$(headroom 0);b=$(headroom 1)
    preferred=$rank
    if (( a<9437184 || b<9437184 || need==1 ));then
        preferred=0; if (( b>a ));then preferred=1;fi
    fi
    echo "rank $rank cpu $cpu free+file-shmem KiB $a $b preferred $preferred"
    bind+=(numactl --preferred="$preferred")
fi
cd "$wp"
invoke() { "${bind[@]}" "$py" -B -u -m research.compact_physics.source_water.worker "$1" "$rev" "$label" "$pilot" "$proof"; }
if [[ $mode == verify ]];then invoke check;exit 0;fi
[[ $(readlink -f "$out/$label") == "$out/$label" ]]
if [[ $mode == reread ]];then [[ $label == pilot-* ]];invoke read;exit 0;fi
set -C
log=$out/$label/worker-$rank.log
if invoke run > "$log" 2>&1 && invoke read >> "$log" 2>&1;then
    tail -5 "$log"
else
    tail -22 "$log" >&2
    exit 1
fi
date -Is
