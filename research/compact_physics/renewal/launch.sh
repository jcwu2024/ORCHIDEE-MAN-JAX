#!/usr/bin/env bash
# Common checked environment. Sourced inside a pinned CPU allocation or a single free test core.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-renew-7ad17f81
wp=$rt/worktrees/$tag
# The annual ranks keep their immutable checkout while native windows run.
if [[ ${BASH_SOURCE[0]} == "$wp-window/research/compact_physics/renewal/launch.sh" ]];then
    wp=$wp-window
fi
out=$rt/outputs/research/$tag
bin=$wp/research/compact_physics/renewal
deps=$rt/transfer/hybrid-batch-581e58bf
kit=$rt/transfer/compact-669-9c68b146f250
py=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
[[ $rev =~ ^[a-f0-9]{40}$ && $(pwd -P) == "$out" ]]
for path in "$wp" "$out" "$bin" "$py" "$rt/data" "$deps"/{optax028,modules,psutil-only} "$kit" "$kit/raw-01" "$bin/launch.sh"; do
    [[ -e $path && $(readlink -f "$path") == "$path" ]]
done
printf '%s  %s\n' 8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$py" \
    9c68b146f25098467cf26ef66726a2aa912821688b23a645061be6605ef4b4b4 "$kit/population.json" \
    c495936bb2a7f13311e424a4b0311fdb7e258f1e6a18690985dc8a05950226c4 "$kit/decks.zip" \
    db6a767ffec72f08039c933132ad35811fac2950bb5f419b9478cd256496f60b "$kit/raw-01/receipt.json" | sha256sum -c --quiet -
(
    cd "$wp"
    [[ $(git rev-parse HEAD) == "$rev" && -z $(git status --porcelain --untracked-files=all) ]]
    [[ $(git rev-parse HEAD:jax_orchidee) == 6219279e75803ed1d36847771e56e18689a55001 ]]
    [[ $(git rev-parse HEAD:research/monthly_coarse_graining) == ccbc734ca4a3db133e661319df600a8e60f1081a ]]
)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$wp" ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_HYBRID_CAMPAIGN=expand_837c9fb5
export ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_REFERENCE_ROOT="$rt/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export TMPDIR="$out" XDG_CACHE_HOME="$out"
export JAX_COMPILATION_CACHE_DIR="$out/cache-${rev:0:12}-$(hostname -s)"
export JAX_ENABLE_COMPILATION_CACHE=true ORCHJAX_DISABLE_COMPILATION_CACHE=0
export PYTHONPATH="$wp:$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION ORCHJAX_RETAIN_LOADED_LATER_BLOCK
