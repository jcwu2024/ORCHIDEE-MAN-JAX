#!/usr/bin/env bash
# An isolated one-year reproduction, from the two models' respective December archives.
set -euo pipefail
[[ $# == 3 && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^dry-231-[0-9]{2}$ && $3 =~ ^[0-9]+$ ]]
rev=$1 label=$2 cpu=$3 physical_run=1
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-unified-54eef0c6-${rev:0:12}/research/compact_physics/physical/launch.sh
[[ $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label ]]
[[ $(sha256sum "$0" | cut -d' ' -f1) == "$(sha256sum "$bin/diagnose.sh"|cut -d' ' -f1)" ]]
date -Is; hostname; uptime; free -m; grep Cpus_allowed_list /proc/self/status
printf '%s  %s\n' f7456ed04f11a3621529525c5169bafec0ca35a120b7872276a7addcbd4557d6 "$rt/transfer/$tag/native231.zip" \
    1bcbeb491fac5dcd8387f7afe03610e8d8b361dca1fa38aef8464e1aae9f52bb "$rt/outputs/research/compact-renew-7ad17f81/panel-01/train/231.0-115.0/run.json" |sha256sum -c -
cd "$wp"
set -C
log="$out/$label.log"
for mode in run read;do
    if [[ "$mode" == run ]];then
        : > "$log"
    fi
    if ! taskset -c "$cpu" nice -n 10 "$py" -B -u -m research.compact_physics.physical.probe "$mode" "$rev" "$label" >> "$log" 2>&1;then
        tail -25 "$log"|cut -c1-230 >&2
        exit 1
    fi
done
tail -4 "$log" |cut -c1-215
sha256sum "$out/$label/read.json"
date -Is
