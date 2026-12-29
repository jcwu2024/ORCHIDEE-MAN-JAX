#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=crwindow
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --time=02:20:00
#SBATCH --no-requeue
#SBATCH --output=window-%j.out
#SBATCH --error=window-%j.err
# The two-year and isolated decline targets are independent research checks.
set -euo pipefail
[[ $# == 5 || $# == 7 ]]
mode=$1 rev=$2 label=$3 before=$4 proof=$5
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-renew-7ad17f81-window/research/compact_physics/renewal/launch.sh
tool=$bin/confirm.sh
[[ $(readlink -f "$tool") == "$tool" && $before =~ ^[0-9]{1,6}$ ]]
printf '%s  %s\n' "$(sha256sum "$tool"|cut -d' ' -f1)" "$0" |sha256sum -c --quiet -
input="$rt/transfer/$tag/leaf-01"
[[ $(readlink -f "$input") == "$input" ]]
(cd "$input" && sha256sum -c --quiet - <<'HASH'
b27a645fc6190813a0c11146c9f41c542c514e03c5af28884ff11dbae28ab3c2  1967/year.json
accd65009e889c7a4158162f28139e47aa70ed09c14fa0265b721e21786e8dba  1967/final.pkl
d4051cab4e7f1f4c8cf6d0113c8170ce540200faf05969b4ad845197480cb270  1972/year.json
d4c8961b7a20772e2dd03712c142841e859cf50c7d449f8c68d15e3ca261b588  1972/final.pkl
HASH
)
if [[ $label =~ ^window-test-0[1-3]$ ]]; then
    [[ -z ${SLURM_JOB_ID:-} && $proof == free && $before -le 216000 ]]
else
    [[ $label == window-01 && $# == 5 && $proof =~ ^[0-9a-f]{64}$ && $before -le 182400 ]]
    printf '%s  %s\n' "$proof" "$out/proof-$label.json" |sha256sum -c --quiet -
    grep -Fq "$rev" "$out/proof-$label.json"
fi
if [[ $mode == check ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label ]]
    running=$(squeue -u liwei -h -o '%Z %o')
    if grep -F "$out" <<<"$running" |grep -F " $label ";then exit 86;fi
    date -Is;sha256sum "$tool" "$bin"/{windows,confirm,qualification,storm}.py "$bin"/../{native_capture.py,winter/{forcing,column,native}.py}
    exit 0
fi
date -Is;hostname;uptime;free -m;grep Cpus_allowed_list /proc/self/status
if [[ $mode == sample ]]; then
    [[ $# == 7 && $proof == free && $(hostname -s) =~ ^ibtest0[1-4]$ && $6 =~ ^[0-9]+$ ]]
    [[ $7 =~ ^(cold|previous|shift089|proof)$ ]]
    cpu=$6
    keys=("$7")
    if [[ ! -e $label ]]; then mkdir "$label";fi
    [[ $(readlink -f "$label") == "$out/$label" ]]
else
    [[ $label == window-01 && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    [[ $SLURM_JOB_PARTITION == cnall && $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 4 && $SLURM_CPUS_PER_TASK == 1 ]]
    if [[ $mode == run ]]; then
        mkdir "$label"
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        grep -F 'TimeLimit=02:20:00 ' "$label/launch" >/dev/null
        awk '/MemAvailable/{ok=($2>=58720256)}END{exit !ok}' /proc/meminfo
        exec srun --nodes=1 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=1 --exact --cpu-bind=cores \
            --kill-on-bad-exit=0 --wait=8400 bash "$tool" worker "$rev" "$label" "$before" "$proof"
    fi
    [[ $mode == worker ]]
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
    case $SLURM_PROCID in
        0) keys=(snow319);;
        1) keys=(snow329);;
        2) keys=(leaf221 late);;
        3) keys=(full-shift089);;
        *) exit 88;;
    esac
fi
run_case() {
    taskset -c "$cpu" "$py" -B -u -m research.compact_physics.renewal.confirm "$1" "$rev" "$label" "$before" "$proof" "$key"
}
cd "$wp"
set -C
err=0
for key in "${keys[@]}";do
    awk '/MemAvailable/{ok=($2>=16777216)}END{exit !ok}' /proc/meminfo
    log="$out/$label/$key.log"
    if [[ $key == proof ]];then
        run_case read > "$log" 2>&1
        tail -1 "$log"
    elif run_case run > "$log" 2>&1 && run_case read >> "$log" 2>&1; then
        tail -3 "$log"
    else
        tail -24 "$log" >&2
        err=1
    fi
done
date -Is
exit "$err"
