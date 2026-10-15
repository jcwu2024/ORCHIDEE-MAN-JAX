#!/bin/bash
set -euo pipefail
date -u +%FT%TZ
hostname
for binding_node in ibc11b09n32 ibc12b03n02 ibc11b02n24; do
  /rmprog/slurm/v22.05.7/bin/scontrol show node "$binding_node"
done
/rmprog/slurm/v22.05.7/bin/sacct -j 15820467,15857765,15869035 --noheader --parsable2 --format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,NodeList
