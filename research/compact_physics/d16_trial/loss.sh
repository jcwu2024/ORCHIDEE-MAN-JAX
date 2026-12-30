#!/usr/bin/env bash
# Read-only D16 forward on free CPU. No differentiation or learning.
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^loss-0[123]$ && $3 =~ ^[0-9]+$ ]]
[[ $(hostname -s) =~ ^ibtest0[1-4]$ && -z ${SLURM_JOB_ID:-} ]]
rev=$1 tag=compact-d16b-a9ecbc05 name=$2 cpu=$3
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tool=research/compact_physics/d16_trial
bin=$rt/transfer/$tag/${rev:0:12}/$tool
repo=$rt/deployment/repository.git
out=$rt/outputs/research/$tag
base=$rt/worktrees/compact-unified-54eef0c6-df0319fd1d2b
deps=$rt/transfer/hybrid-batch-581e58bf
py=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
sample=$rt/transfer/hybrid-d16-74fef2e4/sample.zip
target=fa2231ed1c584db0edca6d62fd53370de46f311b
frozen=$rt/transfer/$tag/fa2231ed1c58
[[ $(pwd -P) == "$out" && $0 == "$bin/loss.sh" && ! -e "$name.json" && ! -L "$name.json" ]]
for f in "$out" "$base" "$bin" "$repo" "$rt/data" "$py" "$sample" "$frozen" "$deps"/{optax028,modules,psutil-only};do
    [[ -e $f && $(readlink -f "$f") == "$f" ]]
done
for f in loss.sh adapter.py; do
    [[ $(git --git-dir="$repo" rev-parse "$rev:$tool/$f") == "$(git hash-object "$bin/$f")" ]]
done
[[ $(git --git-dir="$repo" rev-parse "$target:research/monthly_coarse_graining/d16") == 6b7ba2e0002a5de18f720f8da58f0d5c63c175d0 ]]
for f in ATLAS_MANIFEST.json ATLAS_TRAINING.tsv FORGE_MANIFEST.json FORGE_PROTOCOL.md d15_prefix.py d16/__init__.py d16/exchange.py d16/model.py d16/objective.py d16/restart.py d16/windows.py forge_bench.py forge_method.py forge_pool.py forge_runtime.py forge_steps.py;do
    x=research/monthly_coarse_graining/$f
    [[ $(readlink -f "$frozen/$x") == "$frozen/$x" && $(git --git-dir="$repo" rev-parse "$target:$x") == "$(git hash-object "$frozen/$x")" ]]
done
printf '%s  %s\n' 8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$py" \
  621ae07d33dc388c25cdac98477627979c2716045ccba8e04b3525339f92edc3 "$sample" |sha256sum -c -
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$base" ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_REFERENCE_ROOT="$rt/data" ORCHIDEE_BENCH_GIT="$target"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false ORCHJAX_DISABLE_COMPILATION_CACHE=1
export TMPDIR="$out" XDG_CACHE_HOME="$out" PYTHONPATH="$frozen:$base:$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION ORCHJAX_RETAIN_LOADED_LATER_BLOCK
cd "$base"
[[ $(git rev-parse HEAD) == df0319fd1d2b5c2aee024cb2524e61e17925d4d5 && -z $(git status --porcelain --untracked-files=all) ]]
[[ $(git rev-parse HEAD:jax_orchidee) == 6219279e75803ed1d36847771e56e18689a55001 ]]
set -C
log=$out/$name.log
: > "$log"
taskset -c "$cpu" "$py" -B -c 'from research.compact_physics.supply import quota;from pathlib import Path;import sys;quota.capture(Path(sys.argv[1]),360,prepare=True)' "$out/$name-capacity"
if ! taskset -c "$cpu" nice -n 10 "$py" -B -u "$bin/adapter.py" "$out" "$sample" "$out/$name.json" loss >>"$log" 2>&1;then
    tail -20 "$log"|cut -c1-230 >&2
    exit 1
fi
tail -3 "$log"
sha256sum "$out/$name.json"
date -Is
