#!/usr/bin/env bash
# Strict one-column numerical API check. No Slurm job is accepted here.
set -euo pipefail
[[ $# == 3 && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^direct-[0-9]{2}$ && $3 =~ ^[0-9]+$ ]]
rev=$1 label=$2 cpu=$3 physical_run=1
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-unified-54eef0c6-${rev:0:12}/research/compact_physics/physical/launch.sh
[[ $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label ]]
[[ $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$bin/direct.sh"|cut -d' ' -f1)" ]]
printf '%s  %s\n' 83965d855490cb392d5c5c235b511e889ea51aaea3309765417e775e340cdb90 pilot-03/train/319.0-057.0/seal.json \
  a56c1f930229cfae1cb6cdb00984804d4dd69532b45515399aad54a7ae9f6249 pilot-03/train/319.0-057.0/column.zip |sha256sum -c -
cd "$wp"
parent=df0319fd1d2b5c2aee024cb2524e61e17925d4d5
git diff --exit-code --quiet "$parent" HEAD -- research/compact_physics/{*.py,renewal,physical/{packets,windows,core,inputs,station,water}.py}
[[ $(git diff --name-only "$parent" HEAD -- research/compact_physics/source_water) == research/compact_physics/source_water/thermal.py ]]
date -Is; hostname; uptime; free -m; grep Cpus_allowed_list /proc/self/status
set -C
log="$out/$label.log"
: > "$log"
for mode in run read; do
    if ! taskset -c "$cpu" nice -n 10 "$py" -B -u -m research.compact_physics.physical.direct "$mode" "$rev" "$label" >> "$log" 2>&1;then
        tail -25 "$log"|cut -c1-220 >&2
        exit 1
    fi
done
tail -4 "$log"|cut -c1-215
sha256sum "$out/$label/read.json"
date -Is
