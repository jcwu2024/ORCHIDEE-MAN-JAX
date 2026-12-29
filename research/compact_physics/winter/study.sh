#!/usr/bin/env bash
#SBATCH -J cwcarry
#SBATCH -p cnall
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=carry-%j.out
#SBATCH --error=carry-%j.err
# One offline allocation. The controller never submits, cancels or retries.
set -euo pipefail
umask 077
[[ $# == 4 ]]
mode=$1 rev=$2 probe=$3 pin=$4
[[ $rev =~ ^[a-f0-9]{40}$ && $probe =~ ^probe-[0-9][0-9]$ && $pin =~ ^[a-f0-9]{64}$ ]]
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
printf '%s  %s\n' "$pin" "$probe/run.json" e8573e98623fa7f8ac63709b9d26a9a168a03136f5abada9db4125a11a36a208 cross-02/run.json \
  "$(sha256sum "$tool" | cut -d' ' -f1)" "$0" | sha256sum -c --quiet -
[[ $(cat "$probe/receipt") == "$pin" && $(cat cross-02/receipt) == e8573e98623fa7f8ac63709b9d26a9a168a03136f5abada9db4125a11a36a208 ]]
bash -n "$bin/run.sh"
if [[ $mode == check ]]; then
    [[ -z ${SLURM_JOB_ID:-} ]]
    for arm in full-cross warm natural neighbor plus cross; do
        [[ ! -e "study-$arm" ]]
    done
    sha256sum "$tool" "$bin/run.sh" "$probe/run.json" cross-02/run.json
    exit 0
fi
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
[[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 2 && $SLURM_CPUS_PER_TASK == 1 ]]
if [[ $mode == run ]]; then
    date -Is; hostname; uptime; free -m
    awk '/MemAvailable/{exit ($2 < 24000000)}' /proc/meminfo
    mkdir study-claim
    exec srun --nodes=1 --ntasks=2 --cpus-per-task=1 --exact --cpu-bind=cores --kill-on-bad-exit=0 --wait=5400 \
        bash "$tool" worker "$rev" "$probe" "$pin"
fi
[[ $mode == worker && $SLURM_PROCID =~ ^[01]$ ]]
cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
if [[ $SLURM_PROCID == 0 ]]; then
    arms=(full-cross)
else
    arms=(warm natural neighbor plus cross)
fi
rc=0
for arm in "${arms[@]}"; do
    dir=study-$arm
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
