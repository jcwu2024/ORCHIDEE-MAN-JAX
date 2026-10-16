#!/bin/bash
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-scalar-pool-n32-20261016
R=$P/runtime/outputs/research/global_throughput/server-benchmark/cpu4-15897520
S=/rmprog/slurm/v22.05.7/bin
date -u +%FT%TZ
if "$S/scontrol" show job --details 15897520; then :; else printf 'scontrol aged out; use saved snapshots and sacct\n'; fi
"$S/sacct" -j 15897520 -n -P -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,NodeList,TotalCPU,CPUTimeRAW
if [[ -f $P/runtime/logs/global_scalar_pool_15897520.txt ]]; then tail -n 75 "$P/runtime/logs/global_scalar_pool_15897520.txt"; fi
if [[ -d $R ]]; then find "$R" -maxdepth 4 -type f -not -name '*.pkl' -not -path '*/scalar-worker-cache/*' -printf '%P %s bytes\n'; fi
