#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=cuphys-focus
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=focus-%j.out
#SBATCH --error=focus-%j.err
set -euo pipefail
[[ $# == 4 || $# == 5 ]]
mode=$1 rev=$2 label=$3 proof=$4 physical_run=1
[[ $rev =~ ^[a-f0-9]{40}$ ]]
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-unified-54eef0c6-${rev:0:12}/research/compact_physics/physical/launch.sh
tool=$bin/focus.sh
[[ $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$tool"|cut -d' ' -f1)" ]]
(cd "$wp"; git diff --exit-code --quiet df0319fd1d2b5c2aee024cb2524e61e17925d4d5 HEAD -- research/compact_physics/{*.py,renewal,winter,source_water/{audit,guard}.py,physical/{station,inputs,core,windows,packets,water}.py})
prior=$rt/outputs/research/compact-water-a341f226/nine-01/train
printf '%s  %s\n' 166bd20b4e292fa5f0b8fd1a31271ce11477d6c9d3eb8a8e8d0d51d9a524438d "$rt/transfer/$tag/annual-layout.json" |sha256sum -c -
printf '%s  %s\n' 0e6c22a5ac0a7c349a4e5072cd14695078b3388252f175095e4ea9b24276f92e "$prior/181.0-097.0/run.json" \
  9d7eff1484611f9d0c9ec6fa32213f02ed5598b0b35eac375e837f5907a20af8 "$prior/185.0-097.0/run.json" |sha256sum -c -
[[ $(head -n24 paired-01/181.0-097.0/years.jsonl|sha256sum|cut -d' ' -f1) == cedf9e7763c59d7c868f06fa414813fa28cced03b817a963d73f2aa2b2041158 ]]
[[ $(head -n24 paired-01/185.0-097.0/years.jsonl|sha256sum|cut -d' ' -f1) == 8fdf54fd644632509ecf701f5a3014b708341023ec3145358dacaf416b790632 ]]
date -Is;hostname;uptime;free -m
if [[ $mode == sample ]];then
    [[ $# == 5 && $5 =~ ^[0-9]+$ && $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} ]]
    [[ $label =~ ^january-[0-9]{2}$ && $proof == - ]]
    mkdir "$label"
    need=1 cpu=$5 rank=0 key=185.0-097.0
    years=(1968)
else
    [[ $# == 4 && $label == focus-01 && $proof =~ ^january-[0-9]{2}:[a-f0-9]{64}$ ]]
    readback=$out/${proof%:*}/185.0-097.0-1968/read.json
    [[ $(readlink -f "$readback") == "$readback" ]]
    printf '%s  %s\n' "${proof#*:}" "$readback" |sha256sum -c -
    for term in "\"code\":\"$rev\"" '"matched":true' '"eligible":false' '"year":1968';do grep -Fq "$term" "$readback";done
    # Charge the maximum of the two earlier jobs even when they finish early.
    (( 23400 + 489600 + 10800 <= 576000 ))
    if [[ $mode == check ]];then
        [[ -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label && ! -e .focus-submit ]]
        queue=$(squeue -u liwei -h -o '%j %Z %o')
        if grep -F "cuphys-focus" <<<"$queue";then exit 86;fi
        sha256sum "$tool" "$bin"/{focus,first_clock,inlets,differential,probe}.py "$readback"
        exit 0
    fi
    [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    [[ $SLURM_NTASKS == 2 && $SLURM_CPUS_PER_TASK == 1 && $SLURM_JOB_NUM_NODES == 1 ]]
    if [[ $mode == run ]];then
        mkdir "$label"
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        grep -F 'TimeLimit=01:30:00 ' "$label/launch" >/dev/null
        exec srun --nodes=1 --ntasks=2 --ntasks-per-node=2 --cpus-per-task=1 --exact --cpu-bind=cores \
            --kill-on-bad-exit=0 --wait=5400 bash "$tool" worker "$rev" "$label" "$proof"
    fi
    [[ $mode == worker && $SLURM_PROCID =~ ^[01]$ ]]
    need=2 rank=$SLURM_PROCID
    if [[ $rank == 0 ]];then key=181.0-097.0;years=(1983 1984);else key=185.0-097.0;years=(1969);fi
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
status=0
for year in "${years[@]}";do
    log=$out/$label/$key-$year.log
    : > "$log"
    for act in run read;do
        if ! "${bind[@]}" nice -n 10 "$py" -B -u -m research.compact_physics.physical.focus "$act" "$rev" "$label" "$key" "$year" >>"$log" 2>&1;then
            tail -20 "$log"|cut -c1-230 >&2
            status=1
            break
        fi
    done
    tail -4 "$log"|cut -c1-200
done
date -Is
exit "$status"
