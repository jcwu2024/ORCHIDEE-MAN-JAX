#!/usr/bin/env bash
# Two original small site controls on one otherwise idle test core.
set -euo pipefail
[[ $# == 3 && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^views-[0-9]{2}$ && $3 =~ ^[0-9]+$ ]]
rev=$1 label=$2 cpu=$3 physical_run=1
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-unified-54eef0c6-${rev:0:12}/research/compact_physics/physical/launch.sh
[[ $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label ]]
[[ $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$bin/observation.sh"|cut -d' ' -f1)" ]]
[[ $label != views-02 ]]
printf '%s  %s\n' 048f351fcd1d96068b6a1c8309f888b931e2ad331c131ce399fd4edf3882f134 views-02/329.0-053.0/seal.json \
  d5edc64e1ac82d36a74f1510fd570edb77292bbfd26fc9ceecd63f92c2eeeebf views-02/329.0-053.0/column.zip |sha256sum -c -
cd "$wp"
parent=df0319fd1d2b5c2aee024cb2524e61e17925d4d5
git diff --exit-code --quiet "$parent" HEAD -- research/compact_physics/{*.py,renewal,physical/{packets,windows,core,inputs,station,water}.py}
[[ $(git diff --name-only "$parent" HEAD -- research/compact_physics/source_water) == research/compact_physics/source_water/thermal.py ]]
date -Is; hostname; uptime; free -m; grep Cpus_allowed_list /proc/self/status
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
