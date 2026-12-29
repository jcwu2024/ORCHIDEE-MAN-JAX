#!/usr/bin/env bash
#SBATCH -J cw141
#SBATCH -p cnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:50:00
#SBATCH --no-requeue
#SBATCH --output=warm-%j.out
#SBATCH --error=warm-%j.err
# The new column is already sealed. Observe the full JAX and legacy
# controls in two separate processes, never using each other's state.
set -euo pipefail
umask 077
[[ $# == 3 ]]
mode=$1 rev=$2 label=$3
[[ $rev =~ ^[a-f0-9]{40}$ && $label =~ ^warm-[0-9][0-9]$ ]]
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-thaw-99dea913
out=$rt/outputs/research/$tag
parent=$rt/outputs/research/compact-winter-99dea913/column-warm
native=$out/follow-full-neighbor
wp=$rt/worktrees/$tag
bin=$wp/research/compact_physics/winter
tool=$bin/warm.sh
[[ $(pwd -P) == "$out" ]]
for path in "$wp" "$out" "$bin" "$native" "$parent" "$tool" "$bin"/{run.sh,run.py,native.py,column.py}; do
    [[ -e $path && $(readlink -f "$path") == "$path" ]]
done
(
    cd "$wp"
    [[ $(git rev-parse HEAD) == "$rev" && -z $(git status --porcelain --untracked-files=all) ]]
    git diff --exit-code --quiet b02413aaaf7665dad47ce88e46c9b07828116a68 "$rev" -- \
        jax_orchidee research/monthly_coarse_graining research/compact_physics/{native_capture,native_cycle,winter/native}.py
    git diff --exit-code --quiet e6a3cd2c3a18158cfd6b92e546327f14839e2a58 "$rev" -- \
        research/compact_physics/{activity,transition,phase_scan,snow,domain,global_validation/drivers}.py
    git diff --exit-code --quiet 7733f32ebe42b3f90a3781d2b681dec958edee70 "$rev" -- \
        research/compact_physics/winter/{run.sh,forcing.py}
)
bash -n "$bin/run.sh"
verify_pilot() {
    local path=$1 digest=$2
    for f in "$path"/{receipt,run.json}; do
        [[ $(readlink -f "$f") == "$f" && -f $f ]]
    done
    [[ $(cat "$path/receipt") == "$digest" ]]
    printf '%s  %s\n' "$digest" "$path/run.json" | sha256sum -c --quiet -
    grep -Fq '"ctrl_exact": true' "$path/run.json"
    grep -Fq '"finished": true' "$path/run.json"
    grep -Fq '"release": false' "$path/run.json"
}
verify_pilot "$parent" dfdbf1fe10bf784f94d8ac0023ebf757a32283b5b22f3bb44a0b09425125b864
verify_pilot "$native" 3754edb43e779c58053a288bb521a4fc91f9732e5ad69779c970e79621763be5
printf '%s  %s\n' "$(sha256sum "$tool" | cut -d' ' -f1)" "$0" | sha256sum -c --quiet -
for f in "$label"-{full,legacy}{,.log}; do [[ ! -e $f && ! -L $f ]]; done
if [[ $mode == check ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ! -e $label-claim && ! -L $label-claim ]]
    dirs=$(squeue -h -u "$USER" -o "%Z")
    if grep -Fqx -e "$out" -e "$(dirname "$parent")" <<<"$dirs"; then exit 96; fi
    sha256sum "$bin"/{run.sh,run.py,native.py,column.py,warm.sh} "$parent/run.json" "$native/run.json"
    printf 'Checked warm controls %s %s\n' "$rev" "$label"
    exit 0
fi
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
[[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 1 && $SLURM_CPUS_PER_TASK == 1 ]]
if [[ $mode == run ]]; then
    date -Is; hostname; uptime; free -m
    awk '/MemAvailable/{ok=($2 >= 16777216)} END{exit !ok}' /proc/meminfo
    mkdir "$label-claim"
    exec srun --nodes=1 --ntasks=1 --cpus-per-task=1 --exact --cpu-bind=cores --kill-on-bad-exit=0 --wait=3000 \
        bash "$tool" worker "$rev" "$label"
fi
[[ $mode == worker && $SLURM_PROCID == 0 ]]
cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
set -C
rc=0
for kind in full legacy; do
    id=$label-$kind
    if bash "$bin/run.sh" "$rev" "$cpu" "$kind-warm" "$id" measure > "$id.log" 2>&1 &&
       bash "$bin/run.sh" "$rev" "$cpu" "$kind-warm" "$id" read >> "$id.log" 2>&1; then
        printf 'verified %s %s\n' "$id" "$(cat "$id/receipt")"
    else
        tail -22 "$id.log" >&2
        rc=1
    fi
done
date -Is
exit "$rc"
