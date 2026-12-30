#!/usr/bin/env bash
# Two original small site controls on one otherwise idle test core.
set -euo pipefail
[[ $# == 3 && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^views-[0-9]{2}$ && $3 =~ ^[0-9]+$ ]]
rev=$1 label=$2 cpu=$3 physical_run=1
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-unified-54eef0c6-${rev:0:12}/research/compact_physics/physical/launch.sh
[[ $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label ]]
[[ $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$bin/observation.sh"|cut -d' ' -f1)" ]]
git -C "$wp" diff --exit-code --quiet df0319fd1d2b5c2aee024cb2524e61e17925d4d5 HEAD -- research/compact_physics/{phase_scan.py,transition.py,activity.py,renewal,source_water,physical/{packets,windows,core,inputs,station,water}.py}
date -Is; hostname; uptime; free -m; grep Cpus_allowed_list /proc/self/status
cd "$wp"
set -C
log="$out/$label.log"
: > "$log"
for mode in run read;do
    if ! taskset -c "$cpu" nice -n 10 "$py" -B -u -m research.compact_physics.physical.observe "$mode" "$rev" "$label" >> "$log" 2>&1;then
        tail -25 "$log"|cut -c1-220 >&2
        exit 1
    fi
done
tail -4 "$log"|cut -c1-215
sha256sum "$out/$label/read.json"
date -Is
