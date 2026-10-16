#!/bin/bash
set -euo pipefail
E=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016
bash -n "$E/PROPOSED_CPU4_N32_PILOT.sh"
bash "$E/PROPOSED_CPU4_N32_PILOT.sh" --dry-run > "$E/pilot-target-dry-run.txt"
cat "$E/pilot-target-dry-run.txt"
sha256sum "$E/PROPOSED_CPU4_N32_PILOT.sh"
printf 'model_pilot_submission_executed=false\n'
