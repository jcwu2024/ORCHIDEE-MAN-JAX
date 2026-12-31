#!/usr/bin/env bash
# Explicitly unallocated, short probes. The fit directory is never an output here.
set -euo pipefail
source research/monthly_coarse_graining/d17/runtime.sh
[[ -z "${SLURM_JOB_ID:-}" && "$#" == 2 && "$2" =~ ^[0-9]{1,2}$ ]]
[[ "$1" == cpu || "$1" == gpu ]]
target="$out/probe-c-$rev-$1"
[[ ! -e "$target" && ! -L "$target" ]]
if [[ "$1" == gpu ]]; then
    [[ "$(hostname -s)" =~ ^(ibc13b02n04|gln01)$ ]]
    d17_idle
    d17_env cuda
else
    [[ "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    d17_env cpu
fi
d17_host
exec timeout -k 15s 480s taskset -c "$2,$(($2+1))" "${py[@]}" check_c "$target" "$1"
