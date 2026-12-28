#!/bin/bash
#SBATCH --job-name=paired-resume329
#SBATCH --partition=cnall
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=paired-%j.out
#SBATCH --error=paired-%j.err
# Incident 17765277 only. Never resubmit this receipt. No physics changes.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-paired-78ae28bb1d49
out=$rt/outputs/research/$tag
tool=$rt/worktrees/$tag/research/compact_physics/supply/paired.sh
rev=16a75476c946a241fe6f917a2ffdf8b3e55f2a05
plan=78ae28bb1d497c7b2d959cc09c2998d06ed154c16b0f28559055a1d82b6777a0
quota=6ead2c743602ca83b68f946587c7cb7a344a50c6d6facab3041e4de1a44739c9
study=85640271ec9ef87f616e50ac39f86da85f46f4c03c29332da8ca93558535f921
[[ $(pwd -P) == "$out" && $(readlink -f "$tool") == "$tool" ]]
[[ $(cat submit-01.txt) == 'Submitted batch job 17765277' ]]
[[ -z $(find sites -type l -print -quit) && -z $(find sites -name failure.json -print -quit) ]]
[[ $(find sites -name start.json | wc -l) == 8 && $(find sites -name complete.json | wc -l) == 7 ]]
[[ $(find sites -name run.json | wc -l) == 7 && $(find sites -name 'attempt-*' | wc -l) == 8 ]]
[[ -z $(find sites/329.0-085.0 -name complete.json -print -quit) ]]
sha256sum -c - <<'PINS'
05a7555aeda77b10548fe2f09c65e099d4ea5762dbc1b6840d2cad7ead0932a0  paired-17765277.out
eacaeefa217f3be6baa3ca1393a976836443d34ab89459934f15299b22d0cbb3  paired-17765277.err
a4a71e45b58d8a92f4796ff33b3b6687ea60d69b46b4aa52ea0b3657e2e5a867  sites/329.0-085.0/attempt-4382660d39304981985cebba9299307c/start.json
43209748ddcfb06a6e1f1ac6a44831d559c1a3c4af6dcf284a9ee91f06a40870  sites/103.0-095.0/attempt-c620cc9c21bb4c8d81da85202e8e6b87/run.json
9cc6c515e7df92b57d251681c97412690aea343be7b1abf5a15c71029770d030  sites/143.0-079.0/attempt-33c75483c1e7430ebc093cf737ecd3ed/run.json
602c5628ce788ece1e2bdabd60e4595fa5a501daffc70b944aee108bfc08ce52  sites/167.0-097.0/attempt-58578bdd43fd48b4b0d2f888ca1e2679/run.json
10a0463f3ff9ba49a0a84dc6b112e5df068e2c7a3ad09a881b8f6642b20a37c9  sites/219.0-087.0/attempt-366d364e9c844cac917763243950d83a/run.json
0814e6d6d280d1379ec2b141e1e1264f3fab6ae5ca3983bb13fb2b611b5630e2  sites/259.0-101.0/attempt-0a9cd8871a23426283d61efb41bc3a02/run.json
d7cd011784b7c782569274a1921bb6eec56b46d450efe170b7c266bf5e219cf0  sites/283.0-103.0/attempt-2ee62859b84f40169c17d2bbe3078253/run.json
22356c045f65da397e96c38364432a6cdc1a212b3af3d9aeab9d1a51aec359f8  sites/307.0-087.0/attempt-65201f2548fd43c994e95e819ee77482/run.json
PINS
printf '%s  %s\n' 3f0428e287bf11ef7f3b7624ac862bb24f978814aadbe883a0ce3eafa0ad4eaf "$tool" \
    "$plan" "$rt/transfer/$tag/payload/plan.json" "$study" study.json "$quota" "capacity-$quota.json" | sha256sum -c -
for report in sites/*/attempt-*/run.json; do
    key=$(sha256sum "$report" | cut -d ' ' -f 1)
    [[ -f ${report%/*}/start.json && -f ${report%/*}/complete.json ]]
    grep -Fq "\"report\": \"$key\"" "${report%/*}/complete.json"
done
if [[ $# == 1 && $1 == --check ]]; then
    echo "seven sealed, 329 unfinished, no integration"
    exit 0
fi
[[ $# == 0 && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} ]]
[[ $SLURM_JOB_PARTITION == cnall && $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 4 && $SLURM_CPUS_PER_TASK == 1 ]]
for _ in {1..30}; do
    [[ -s submit-02.txt ]] && break
    sleep 1
done
[[ $(cat submit-02.txt) == "Submitted batch job $SLURM_JOB_ID" ]]
date -u
echo 'Recovery of 17765277. Revalidate seven, new cold attempt for 329.0-085.0 only.'
# The site's default WaitTime is 50 seconds after the FIRST exit, including a successful one.
# Keep the frozen worker and real four-rank allocation. Slurm's job limit still applies.
exec /rmprog/slurm/v22.05.7/bin/srun --wait=2400 --nodes=1 --ntasks=4 --cpus-per-task=1 \
    --exact --cpu-bind=cores --kill-on-bad-exit=0 bash "$tool" worker "$rev" "$plan" "$quota" "$study"
