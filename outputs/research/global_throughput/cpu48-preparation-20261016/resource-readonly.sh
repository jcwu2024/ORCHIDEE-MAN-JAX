#!/bin/bash
set -euo pipefail
S=/rmprog/slurm/v22.05.7/bin
date -u +%FT%TZ
hostname
"$S/sinfo" -h -p cnall,cnmix,gnall -o 'partition=%P nodes=%D cpus=%c memory_MiB=%m gres=%G features=%f'
for partition in cnall cnmix gnall; do
  "$S/scontrol" show partition "$partition"
done
"$S/sinfo" -N -h -p cnall -t idle -o 'idle_node=%N cpus=%c memory_MiB=%m load=%O state=%T' | awk 'NR<=16'
"$S/scontrol" show node ibc11b09n32
