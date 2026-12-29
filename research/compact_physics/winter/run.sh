#!/usr/bin/env bash
# Invocation from the independent output directory. Never submits work.
set -euo pipefail
umask 077
[[ $# == 5 ]]
code=$1 cpu=$2 arm=$3 label=$4 action=$5
[[ $code =~ ^[0-9a-f]{40}$ && $cpu =~ ^[0-9]{1,3}$ && $label =~ ^[a-z][a-z0-9-]{1,39}$ ]]
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-thaw-99dea913
wp=$rt/worktrees/$tag
out=$rt/outputs/research/$tag
tool=$wp/research/compact_physics/winter/run.sh
deps=$rt/transfer/hybrid-batch-581e58bf
py=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
[[ $(pwd -P) == "$out" && $(readlink -f "$0") == "$tool" ]]
for f in "$wp" "$py" "$rt/data" "$deps"/{optax028,modules,psutil-only} "$tool" "$out" "$rt/transfer/compact-669-9c68b146f250"; do
    [[ -e $f && $(readlink -f "$f") == "$f" ]]
done
printf '%s  %s\n' 8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$py" | sha256sum -c --quiet -
cd "$wp"
[[ $(git rev-parse HEAD) == "$code" && -z $(git status --porcelain --untracked-files=all) ]]
[[ $(git rev-parse HEAD:jax_orchidee) == 6219279e75803ed1d36847771e56e18689a55001 ]]
[[ $(git rev-parse HEAD:research/monthly_coarse_graining) == ccbc734ca4a3db133e661319df600a8e60f1081a ]]
if [[ $arm == tail-* || $arm == resume || $arm == sun-* ]]; then
    # The prefix and suffix share every executable Compact formula.
    git diff --exit-code --quiet e6a3cd2c3a18158cfd6b92e546327f14839e2a58 "$code" -- \
        research/compact_physics/{activity,transition,phase_scan,snow,domain,global_validation/drivers}.py
    if [[ $arm == tail-repeat ]]; then
        git diff --exit-code --quiet b02413aaaf7665dad47ce88e46c9b07828116a68 "$code" -- \
            research/compact_physics/{activity,transition,phase_scan,snow,domain,global_validation/drivers}.py
    fi
fi
hostname; date -Is; uptime; free -m; grep Cpus_allowed_list /proc/self/status
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    [[ $arm != chain ]]
    [[ $(hostname -s) =~ ^ibtest0[1-4]$ && $arm != plus && $arm != tail-* && ( $arm != full-* || $arm == full-probe ) ]]
    [[ $arm != sun-* || $arm == sun-check || $arm == sun-warm ]]
else
    [[ $SLURM_JOB_PARTITION == cnall && $SLURM_CPUS_PER_TASK == 1 && -z ${SLURM_ARRAY_TASK_ID:-} ]]
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$wp" ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_HYBRID_CAMPAIGN=expand_837c9fb5
export ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_REFERENCE_ROOT="$rt/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export TMPDIR="$out" XDG_CACHE_HOME="$out"
export JAX_COMPILATION_CACHE_DIR="$out/cache-${code:0:12}-$(hostname -s)"
export JAX_ENABLE_COMPILATION_CACHE=true ORCHJAX_DISABLE_COMPILATION_CACHE=0
export PYTHONPATH="$wp:$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION ORCHJAX_RETAIN_LOADED_LATER_BLOCK
exec taskset -c "$cpu" "$py" -B -u -m research.compact_physics.winter.run "$arm" "$label" "$code" "$action"
