#!/usr/bin/env bash
set -euo pipefail
source research/monthly_coarse_graining/d18/runtime.sh
[[ $# == 4 && -z "${SLURM_JOB_ID:-}" && "$3" =~ ^(pair|example|replay|replay-small|candidate)$ ]]
if [[ "$1" == cpu ]];then [[ "$3" != example ]];fi
d18_run "$@"
