#!/usr/bin/env bash
set -euo pipefail
source research/monthly_coarse_graining/d18/runtime.sh
[[ $# == 4 && -z "${SLURM_JOB_ID:-}" && "$3" =~ ^(pair|replay-small|candidate|candidate-roll)$ ]]
d18_run "$@"
