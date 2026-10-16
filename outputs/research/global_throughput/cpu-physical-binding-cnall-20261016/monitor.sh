#!/bin/bash
set -euo pipefail
E=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016
S=/rmprog/slurm/v22.05.7/bin
date -u +%FT%TZ
if "$S/scontrol" show job --details 15895364; then :; else printf 'scontrol aged out; use saved snapshots and sacct\n'; fi
"$S/squeue" -j 15895364 -o '%.18i %.10P %.24j %.2t %.10M %.10l %R'
"$S/sacct" -j 15895364 --noheader --parsable2 --format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,NodeList,TotalCPU,CPUTimeRAW
R=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015/cnall-v2
if [[ -f $R/variant-exit-codes.tsv ]]; then cat "$R/variant-exit-codes.tsv"; fi
