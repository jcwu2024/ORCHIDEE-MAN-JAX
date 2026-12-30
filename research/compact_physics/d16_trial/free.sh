#!/usr/bin/env bash
# One frozen Python tool over the existing detached Compact checkout, without Slurm.
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^[0-9a-f]{40}$ && ($2 == 005.0-069.0 || $2 == 305.0-097.0) && $3 =~ ^0[123]$ && $4 =~ ^[0-9]+$ ]]
[[ $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} ]]
rev=$1 key=$2 serial=$3 cpu=$4
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-d16b-a9ecbc05
tool=research/compact_physics/d16_trial
bin=$rt/transfer/$tag/${rev:0:12}/$tool
repo=$rt/deployment/repository.git
physical=df0319fd1d2b5c2aee024cb2524e61e17925d4d5
base=$rt/worktrees/compact-unified-54eef0c6-${physical:0:12}
out=$rt/outputs/research/$tag
deps=$rt/transfer/hybrid-batch-581e58bf
kit=$rt/transfer/compact-669-9c68b146f250
py=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
[[ $(pwd -P) == "$out" && "$0" == "$bin/free.sh" && ! -e "$key-$serial" && ! -L "$key-$serial" ]]
for f in "$out" "$base" "$bin" "$repo" "$rt/data" "$py" "$kit/raw-01" "$deps"/{optax028,modules,psutil-only};do
    [[ -e $f && $(readlink -f "$f") == "$f" ]]
done
for f in free.sh make.py; do
    [[ $(git --git-dir="$repo" rev-parse "$rev:$tool/$f") == "$(git hash-object "$bin/$f")" ]]
done
printf '%s  %s\n' 8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$py" \
    9c68b146f25098467cf26ef66726a2aa912821688b23a645061be6605ef4b4b4 "$kit/population.json" \
    c495936bb2a7f13311e424a4b0311fdb7e258f1e6a18690985dc8a05950226c4 "$kit/decks.zip" \
    db6a767ffec72f08039c933132ad35811fac2950bb5f419b9478cd256496f60b "$kit/raw-01/receipt.json" | sha256sum -c --quiet -
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$base" ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_HYBRID_CAMPAIGN=expand_837c9fb5
export ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_REFERENCE_ROOT="$rt/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false ORCHJAX_DISABLE_COMPILATION_CACHE=1
export TMPDIR="$out" XDG_CACHE_HOME="$out" PYTHONPATH="$base:$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION ORCHJAX_RETAIN_LOADED_LATER_BLOCK
cd "$base"
[[ $(git rev-parse HEAD) == "$physical" && -z $(git status --porcelain --untracked-files=all) ]]
[[ $(git rev-parse HEAD:research/compact_physics) == dbba1e469003ce0d08787ce693238e7cfa7aef0b ]]
[[ $(git rev-parse HEAD:jax_orchidee) == 6219279e75803ed1d36847771e56e18689a55001 ]]
set -C
log=$out/$key-$serial.log
: > "$log"
for mode in run read; do
    if ! taskset -c "$cpu" nice -n 10 "$py" -B -u "$bin/make.py" "$mode" "$key" "$rev" "$serial" >> "$log" 2>&1;then
        tail -24 "$log" | cut -c1-300 >&2
        exit 1
    fi
done
tail -5 "$log" | cut -c1-240
date -Is
