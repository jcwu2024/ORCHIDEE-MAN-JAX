#!/usr/bin/env bash
#SBATCH -J cw249
#SBATCH -p cnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:20:00
#SBATCH --no-requeue
#SBATCH --output=anchor-%j.out
#SBATCH --error=anchor-%j.err
# One intervention. No dispatch from this script except the single srun step.
set -euo pipefail
umask 077
[[ $# == 3 ]]
mode=$1 rev=$2 label=$3
[[ $rev =~ ^[a-f0-9]{40}$ && $label =~ ^anchor-[0-9][0-9]$ ]]
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-thaw-99dea913
out=$rt/outputs/research/$tag
parent=$rt/outputs/research/compact-winter-99dea913/study-full-cross
wp=$rt/worktrees/$tag
bin=$wp/research/compact_physics/winter
tool=$bin/chain.sh
[[ $(pwd -P) == "$out" ]]
for path in "$wp" "$out" "$bin" "$parent" "$tool" "$bin"/{run.sh,run.py,chain.py} "$parent"/{run.json,receipt,daily.npz,restart.npz,cold.npz}; do
    [[ -e $path && $(readlink -f "$path") == "$path" ]]
done
(
    cd "$wp"
    [[ $(git rev-parse HEAD) == "$rev" && -z $(git status --porcelain --untracked-files=all) ]]
    git diff --exit-code --quiet 320bd8b362763a2fcb1b9a5c5630852155e4689f "$rev" -- \
        jax_orchidee research/monthly_coarse_graining research/compact_physics/native_capture.py
)
bash -n "$bin/run.sh"
pin=f6873b1a2c06bd1ed46f1e966ab2e557a6b188aceabd4058cfee976197946ced
[[ $(cat "$parent/receipt") == "$pin" ]]
printf '%s  %s\n' "$pin" "$parent/run.json" \
    4bce5dbb1aaab2b60e5027fcf7265e8d42738f33f912228df3b17ed4355dd058 "$parent/restart.npz" \
    b4686030dbda9a59428be50a2e870bf032e7c19ca8edc420acab41f4c774ea4f "$parent/daily.npz" \
    cce5445ed79e8a9600928981b1cd5d6241429917c43cf25221f4193a207ad324 "$parent/cold.npz" \
    "$(sha256sum "$tool" | cut -d' ' -f1)" "$0" | sha256sum -c --quiet -
grep -Fq '"ctrl_exact": true' "$parent/run.json"
grep -Fq '"finished": true' "$parent/run.json"
grep -Fq '"release": false' "$parent/run.json"
[[ ! -e $label && ! -L $label && ! -e $label.log && ! -L $label.log ]]
if [[ $mode == check ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ! -e $label-claim ]]
    dirs=$(squeue -h -u "$USER" -o "%Z")
    if grep -Fqx -e "$out" -e "$(dirname "$parent")" <<<"$dirs"; then exit 96; fi
    sha256sum "$bin"/{run.sh,run.py,chain.py,chain.sh} "$parent"/{run.json,daily.npz,restart.npz,cold.npz}
    printf 'Checked single native continuation %s %s\n' "$rev" "$label"
    exit 0
fi
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
[[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 1 && $SLURM_CPUS_PER_TASK == 1 ]]
if [[ $mode == run ]]; then
    date -Is; hostname; uptime; free -m
    awk '/MemAvailable/{ok=($2 >= 16777216)} END{exit !ok}' /proc/meminfo
    mkdir "$label-claim"
    export WINTER_END=$(($(date +%s) + 8320))
    if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ && $SLURM_JOB_END_TIME -lt $WINTER_END ]]; then
        export WINTER_END=$SLURM_JOB_END_TIME
    fi
    exec srun --nodes=1 --ntasks=1 --cpus-per-task=1 --exact --cpu-bind=cores --kill-on-bad-exit=0 --wait=8400 \
        bash "$tool" worker "$rev" "$label"
fi
[[ $mode == worker && $SLURM_PROCID == 0 && $WINTER_END =~ ^[0-9]+$ ]]
cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
set -C
if bash "$bin/run.sh" "$rev" "$cpu" chain "$label" measure > "$label.log" 2>&1 &&
   bash "$bin/run.sh" "$rev" "$cpu" chain "$label" read >> "$label.log" 2>&1; then
    printf 'verified %s %s\n' "$label" "$(cat "$label/receipt")"
    grep -F '"complete_50":' "$label/run.json"
else
    tail -22 "$label.log" >&2
    exit 1
fi
date -Is
