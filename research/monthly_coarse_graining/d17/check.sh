#!/usr/bin/env bash
# Free, non-promotable small tests only. Public CPU and GPU paths both use JAX 0.4.38.
set -euo pipefail
source research/monthly_coarse_graining/d17/runtime.sh
[[ "$#" == 4 && "$1" == "$rev" && "$2" =~ ^[0-9]{1,3}$ && "$3" =~ ^(cpu|gpu|input|forward|shape|scale|edge|relay|isolate|segment|transfer)$ && "$4" =~ ^[a-z0-9-]+$ ]]
target="$out/$4"
[[ -z "${SLURM_JOB_ID:-}" && ! -e "$target" && ! -L "$target" ]]
d17_host
cores=$2
if [[ "$3" == gpu ]];then
    [[ "$(hostname -s)" =~ ^(ibc13b02n04|gln01)$ ]]
    d17_idle
    d17_env cuda
else
    [[ "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    if [[ "$3" == relay || "$3" == transfer ]];then cores="$2,$(($2+1))";fi
    d17_env cpu
fi
exec timeout -k 15s 480s taskset -c "$cores" "${py[@]}" smoke "$3" "$target" --width 16
