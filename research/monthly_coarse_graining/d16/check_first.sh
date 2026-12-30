#!/usr/bin/env bash
# D16 light CPU smoke only. No Slurm path.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-d16-first-fa2231ed
old=$rt/transfer/hybrid-d16-74fef2e4
dev=$rt/transfer/hybrid-canopy-7fac24de
trial=$rt/outputs/research/compact-d16b-a9ecbc05
tp=$rt/transfer/$tag
out=$rt/outputs/research/$tag
base=$rt/worktrees/hybrid-d15-20261230
compat=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
deps=$rt/transfer/hybrid-batch-581e58bf
[[ "${1:-}" =~ ^r[0-9]{2}$ && "${2:-}" =~ ^[0-9]{1,2}$ && "$#" == 2 ]]
[[ "$(hostname -s)" =~ ^ibtest0[1-4]$ && -z "${SLURM_JOB_ID:-}" && ! -e "$out/$1" ]]
wd="$tp/$1"
test "$(pwd -P)" = "$wd"
for path in "$tp" "$tp/tail.zip" "$old/sample.zip" "$dev/data/shards.json" "$dev/evidence" "$trial" "$wd" "$base" "$out" "$compat" "$deps" "$wd/registration.json"; do
    test -e "$path" && test "$(readlink -f "$path")" = "$path" || exit 2
done
read -r sha origin sample < identity.txt
[[ "$sha" =~ ^[a-f0-9]{40}$ && "$origin" == 6612ad70a58e62fa7a19625cf541330109a8c1fb ]]
[[ "$sample" == 621ae07d33dc388c25cdac98477627979c2716045ccba8e04b3525339f92edc3 ]]
test "$(git --git-dir="$base/.git" rev-parse HEAD)" = "$origin"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "refs/experiments/$tag/$1")" = "$sha"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "$sha:jax_orchidee")" = 6219279e75803ed1d36847771e56e18689a55001
sha256sum -c checks.sha256
printf '%s  %s\n' "$sample" "$old/sample.zip" \
  8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat" | sha256sum -c -
printf '%s  %s\n' 35fec83910fce772e0a207d4d3532251f2efd8485a62a73dc9e4a3121b067981 "$tp/tail.zip" \
  d3ee7efd2da283492d9e22d8cd789531b1cd96e8548dcc153143890469d4b06a "$dev/data/shards.json" | sha256sum -c -
hostname
date -u
uptime
free -m | head -2
test "$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)" -gt 20000
lfs quota -u "$(id -un)" "$rt"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_BENCH_GIT="$sha" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_REPO_ROOT="$dev/evidence" ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_OUTPUT_ROOT="$out"
export ORCHIDEE_REFERENCE_ROOT="$dev/evidence/reference"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false ORCHJAX_DISABLE_COMPILATION_CACHE=1
export TMPDIR="$out" XDG_CACHE_HOME="$out"
export PYTHONPATH="$wd:$base:$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION
exec timeout -k 30s 600s taskset -c "$2" "$compat" -B -u -m research.monthly_coarse_graining.d16.first \
    "$out/$1"
