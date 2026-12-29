#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --nodes=1
#SBATCH --job-name=crrecover
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=recover-%j.out
#SBATCH --error=recover-%j.err
# Explicit time, task and task-per-node overrides must match the ticket.
set -euo pipefail
[[ $# == 4 || $# == 5 ]]
mode=$1 label=$2 token=$3 signature=$4
top=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
path=compact-renew-7ad17f81
src=$top/transfer/$path/recovery-01
dest=$top/worktrees/$path
case "$label" in
    probes-02) rev=d56b3695e588e4f37d7ff1bf4ce1fd8f4bfab0c6; parent=probes-01; old=17784817;;
    window-02) rev=bd1f84f5380591daf47703168c04f5eeff86bf42; parent=window-01; old=17788649; dest=$dest-window;;
    *) exit 85;;
esac
source "$dest/research/compact_physics/renewal/launch.sh"
[[ "$wp" == "$dest" && $(readlink -f "$src") == "$src" ]]
[[ "$token" =~ ^[a-f0-9]{64}$ && "$signature" =~ ^[a-f0-9]{64}$ ]]
ticket=ticket-$label.json
echo "$signature  $src/checksums" |sha256sum -c --quiet -
(cd "$src"; sha256sum -c --quiet checksums)
cmp -s "$src/recover.sh" "$0"
[[ -f "$ticket" && ! -L "$ticket" && ! -L "$ticket.sha256" && $(cat "$ticket.sha256") == "$token" ]]
echo "$token  $ticket" |sha256sum -c --quiet -
test "$(cat submitted-$parent/receipt)" = "Submitted batch job $old"
read -r ranks seconds held < <(python3 -B -c '
import json,sys
t=json.load(open(sys.argv[1]))
assert t["code"]==sys.argv[2] and t["label"]==sys.argv[3] and not t["release"]
assert 1<=t["ranks"]==t["per_node"]<=4 and 600<=t["seconds"]<=8400
assert 0<=t["charged_or_reserved_before"]<=216000-t["ranks"]*t["seconds"]
print(t["ranks"],t["seconds"],t["charged_or_reserved_before"])' "$ticket" "$rev" "$label")
if [[ "$mode" == check || "$mode" == run ]];then
    prev=$(sacct -nXP -j "$old" -o JobID,State)
    [[ $prev =~ ^$old\|(COMPLETED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|FAILED)\|?$ ]]
    [[ ! -e "$label" && ! -L "$label" ]]
    if [[ "$mode" == check ]];then
        [[ -z ${SLURM_JOB_ID:-} ]]
        if [[ "$label" == probes-02 ]]; then bash "$bin/campaign.sh" check "$rev" "$label";fi
        echo "prior $prev key $label ranks $ranks seconds $seconds charged $held max $((held+ranks*seconds))"
        exit 0
    fi
fi
if [[ "$mode" == verify ]];then
    [[ $# == 5 && $5 =~ ^[0-9]+$ && -z ${SLURM_JOB_ID:-} && $(hostname -s) =~ ^ibtest0[1-4]$ ]]
    [[ ! -e "$label" && ! -L "$label" ]]
    rank=0; cpu=$5
else
    [[ $# == 4 && $SLURM_JOB_ID =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    [[ $SLURM_JOB_PARTITION == cnall && $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == "$ranks" && $SLURM_CPUS_PER_TASK == 1 ]]
    if [[ "$mode" == run ]];then
        mkdir "$label"
        if [[ "$label" == probes-02 ]]; then mkdir "$label"/{train,dev,test};fi
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        limit=$(printf '%02d:%02d:%02d' "$((seconds/3600))" "$((seconds/60%60))" "$((seconds%60))")
        grep -Fq "TimeLimit=$limit " "$label/launch"
        export RENEW_END=$(($(date +%s)+seconds-65))
        if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]] && (( SLURM_JOB_END_TIME-60 < RENEW_END ));then
            export RENEW_END=$((SLURM_JOB_END_TIME-60))
        fi
        exec srun --nodes=1 --ntasks="$ranks" --ntasks-per-node="$ranks" --cpus-per-task=1 --exact \
            --cpu-bind=cores --kill-on-bad-exit=0 --wait="$seconds" bash "$src/recover.sh" worker "$label" "$token" "$signature"
    fi
    [[ "$mode" == worker && $SLURM_PROCID =~ ^[0-3]$ && $RENEW_END =~ ^[0-9]+$ ]]
    rank=$SLURM_PROCID
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
fi
date -Is;hostname;uptime;free -m;grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
[[ $(awk '/Mems_allowed_list/{print $2}' /proc/self/status) == 0-1 ]]
nr=$ranks
if [[ "$mode" == verify ]];then nr=1;fi
awk -v n="$nr" '/MemAvailable/{ok=($2>=(4+n*12)*1048576)}END{exit !ok}' /proc/meminfo
headroom() {
    awk '$3=="MemFree:"{f=$4} $3=="FilePages:"{p=$4} $3=="Shmem:"{s=$4} END{printf "%.0f\n",f+p-s}' "/sys/devices/system/node/node$1/meminfo"
}
a=$(headroom 0);b=$(headroom 1)
[[ $a =~ ^[0-9]+$ && $b =~ ^[0-9]+$ ]]
# Place only these processes' new pages, prefer the less pressured socket.
# This does not change allowed CPUs, move pages or reserve NUMA nodes.
best=0; spare=$a; other=$b
if (( b>a )); then best=1; spare=$b; other=$a;fi
both=$((spare+other))
(( both > 0 ))
count=$(((nr*spare+both/2)/both))
if (( rank>=count && other>12582912 ));then best=$((1-best));fi
echo "rank $rank cpu $cpu free+file-shmem KiB $a $b preferred $best"
bind=(taskset -c "$cpu" numactl --preferred="$best")
"${bind[@]}" numactl --show
cd "$wp"
function window_action {
    "${bind[@]}" "$py" -B -u "$src/recover.py" "$1" "$label" "$token" "$ranks" "$seconds" "${@:2}"
}
if [[ "$mode" == verify ]];then
    window_action verify
    if [[ "$label" == probes-02 ]];then
        cd "$out"; "${bind[@]}" bash "$bin/campaign.sh" verify "$rev" "$label" "$cpu"
    fi
    exit 0
fi
if [[ "$label" == probes-02 ]];then
    window_action probe
    cd "$out"
    exec "${bind[@]}" bash "$bin/campaign.sh" worker "$rev" "$label"
fi
read -ra keys < <(python3 -B -c 'import json,sys;t=json.load(open(sys.argv[1]));print(*t["keys"][int(sys.argv[2])::t["ranks"]])' "$out/$ticket" "$rank")
(( ${#keys[@]}>0 ))
set -C
err=0
for key in "${keys[@]}";do
    [[ $key =~ ^(snow319|snow329|leaf221|late|full-shift089)$ ]]
    log="$out/$label/$key.log"
    if window_action run "$key" > "$log" 2>&1 && window_action read "$key" >> "$log" 2>&1; then
        tail -3 "$log"
    else
        tail -12 "$log" >&2
        err=1
    fi
done
date -Is
exit "$err"
