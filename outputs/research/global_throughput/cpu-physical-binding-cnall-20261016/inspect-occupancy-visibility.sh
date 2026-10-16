#!/bin/bash
set -euo pipefail
E=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016
S=/rmprog/slurm/v22.05.7/bin
"$S/squeue" --all --nodelist=ibc11b02n24 -o '%.18i %.10P %.24j %.8u %.2t %.10M %.10l %R' > "$E/target-queue-all-visible.txt"
"$S/scontrol" show config | awk '$1 == "PrivateData" || $1 == "SelectType" || $1 == "SelectTypeParameters" || $1 == "TaskPlugin" {print}' > "$E/occupancy-visibility-config.txt"
cat "$E/target-queue-all-visible.txt"
cat "$E/occupancy-visibility-config.txt"
