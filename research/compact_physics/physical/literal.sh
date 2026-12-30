#!/usr/bin/env bash
# Unmodified local active HYDROL statements. No full driver or new climate cases.
set -euo pipefail
[[ $# == 3 && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^literal-[0-9]{2}$ && $3 =~ ^[0-9]+$ ]]
rev=$1 label=$2 cpu=$3 physical_run=1
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-unified-54eef0c6-${rev:0:12}/research/compact_physics/physical/launch.sh
[[ $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} && ! -e $label && ! -L $label ]]
[[ $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$bin/literal.sh"|cut -d' ' -f1)" ]]
tr=$rt/transfer/$tag
pin=e110d60b727d2fd42fd138da52e86754d2eff2a8d7ffff0034d2afbc32eb1275
source_sha=4aec943645561000f596219b428d887efb7def387af51dc003c07c38b13a7b4a
printf '%s  %s\n' "$pin" "$tr/literal-cases.json" "$source_sha" "$tr/literal.f90" | sha256sum -c -
date -Is; hostname; uptime; free -m; grep Cpus_allowed_list /proc/self/status
set -C
mkdir "$label"
L=$out/$label
cd "$wp"
run=(taskset -c "$cpu" nice -n 10)
"${run[@]}" "$py" -B -c 'from pathlib import Path;import sys;from research.compact_physics.supply.quota import capture;capture(Path(sys.argv[1]),480,paired=True)' "$L"
cp -n "$tr/literal.f90" "$L/check.f90"
cmp "$tr/literal.f90" "$L/check.f90"
gfortran --version|head -3
"${run[@]}" gfortran -O0 -ffp-contract=off -fcheck=all -ffree-line-length-none -o "$L/check" "$L/check.f90"
sha256sum "$L/check"
command=("$py" -B -u -m research.compact_physics.physical.source_control)
"${run[@]}" "${command[@]}" run "$label" "$pin" "$rev" |tee "$L/control.log"
token=$(sha256sum "$L/run.json"|cut -d' ' -f1)
"${run[@]}" "${command[@]}" read "$L" "$token" |tee "$L/read.log"
echo "$token"
date -Is
