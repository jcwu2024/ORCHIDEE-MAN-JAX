#!/usr/bin/env bash
#SBATCH -J cwcolumn
#SBATCH -p cnall
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=column-%j.out
#SBATCH --error=column-%j.err
# One offline allocation. The controller never submits, cancels or retries.
set -euo pipefail
umask 077
[[ $# == 6 ]]
mode=$1 rev=$2 probe=$3 pin=$4 pilot=$5 pilot_pin=$6
[[ $rev =~ ^[a-f0-9]{40}$ && $probe =~ ^probe-[0-9][0-9]$ && $pin =~ ^[a-f0-9]{64}$ ]]
[[ $pilot =~ ^snow319-[0-9][0-9]$ && $pilot_pin =~ ^[a-f0-9]{64}$ ]]
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-winter-99dea913
out=$rt/outputs/research/$tag
wp=$rt/worktrees/$tag
bin=$wp/research/compact_physics/winter
tool=$bin/study.sh
[[ $(pwd -P) == "$out" && $(readlink -f "$wp") == "$wp" && $(readlink -f "$bin") == "$bin" ]]
(
  cd "$wp"
  [[ $(git rev-parse HEAD) == "$rev" && -z $(git status --porcelain --untracked-files=all) ]]
)
printf '%s  %s\n' "$pin" "$probe/run.json" "$pilot_pin" "$pilot/run.json" \
  "$(sha256sum "$tool" | cut -d' ' -f1)" "$0" | sha256sum -c --quiet -
[[ $(cat "$probe/receipt") == "$pin" && $(cat "$pilot/receipt") == "$pilot_pin" ]]
grep -Fq "\"code\": \"$rev\"" "$probe/run.json"
# Compact pilot predates only the independent full-JAX observer fix.
compact_rev=c677cdd97e072d9e05c629a1fda75dd94a098d64
grep -Fq "\"code\": \"$compact_rev\"" "$pilot/run.json"
(
    cd "$wp"
    git merge-base --is-ancestor "$compact_rev" "$rev"
    expected=$(printf 'research/compact_physics/winter/%s\n' native.py study.sh)
    [[ $(git diff --name-only "$compact_rev" "$rev") == "$expected" ]]
)
grep -Fq '"ctrl_exact": true' "$pilot/run.json"
grep -Fq '"arm": "snow319"' "$pilot/run.json"
grep -Fq '"arm": "full-probe"' "$probe/run.json"
full=(full-snow319 full-snow329)
compact=(snow329 warm natural cross neighbor plus)
bash -n "$bin/run.sh"
if [[ $mode == check ]]; then
    [[ -z ${SLURM_JOB_ID:-} ]]
    [[ ! -e column-claim ]]
    for arm in "${full[@]}" "${compact[@]}"; do
        [[ ! -e "column-$arm" && ! -e "column-$arm.log" ]]
    done
    sha256sum "$tool" "$bin/run.sh" "$probe/run.json" "$pilot/run.json"
    exit 0
fi
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
[[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 2 && $SLURM_CPUS_PER_TASK == 1 ]]
if [[ $mode == run ]]; then
    date -Is; hostname; uptime; free -m
    awk '/MemAvailable/{exit ($2 < 24000000)}' /proc/meminfo
    mkdir column-claim
    exec srun --nodes=1 --ntasks=2 --cpus-per-task=1 --exact --cpu-bind=cores --kill-on-bad-exit=0 --wait=5400 \
        bash "$tool" worker "$rev" "$probe" "$pin" "$pilot" "$pilot_pin"
fi
[[ $mode == worker && $SLURM_PROCID =~ ^[01]$ ]]
cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
if [[ $SLURM_PROCID == 0 ]]; then
    arms=("${full[@]}")
else
    arms=("${compact[@]}")
fi
rc=0
for arm in "${arms[@]}"; do
    dir=column-$arm
    printf 'starting %s %s %s %s\n' "$SLURM_JOB_ID" "$SLURM_PROCID" "$arm" "$(date -Is)"
    if [[ -e $dir || -e $dir.log ]]; then
        echo "refused duplicate $dir"
        rc=1
        continue
    fi
    if bash "$bin/run.sh" "$rev" "$cpu" "$arm" "$dir" measure > "$dir.log" 2>&1 &&
       bash "$bin/run.sh" "$rev" "$cpu" "$arm" "$dir" read >> "$dir.log" 2>&1; then
        echo "read back $arm $(cat "$dir/receipt")"
    else
        rc=1
        tail -30 "$dir.log" >&2
    fi
done
date -Is
exit "$rc"
