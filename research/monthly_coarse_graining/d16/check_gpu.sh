#!/usr/bin/env bash
# One free V100 replay. Never use sbatch or wait for a card. No existing output is opened for writing.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-d16-74fef2e4
tp=$rt/transfer/$tag
out=$rt/outputs/research/$tag
base=$rt/worktrees/hybrid-d15-20261230
compat=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1
deps=$rt/transfer/hybrid-batch-581e58bf
[[ "$#" == 2 && "$1" =~ ^r[0-9]{2}$ && "$2" =~ ^[0-9]{1,3}$ ]]
[[ "$(hostname -s)" =~ ^(ibc13b02n04|gln01)$ && -z "${SLURM_JOB_ID:-}" && ! -e "$out/$1" ]]
wd="$tp/$1"
test "$(pwd -P)" = "$wd"
for path in "$tp" "$tp/sample.zip" "$wd" "$base" "$out" "$out/r02" "$compat" "$deps" "$wd/registration.json"; do
    test -e "$path" && test "$(readlink -f "$path")" = "$path" || exit 2
done
read -r sha origin sample < identity.txt
[[ "$sha" =~ ^[a-f0-9]{40}$ && "$origin" == 6612ad70a58e62fa7a19625cf541330109a8c1fb ]]
[[ "$sample" == 621ae07d33dc388c25cdac98477627979c2716045ccba8e04b3525339f92edc3 ]]
test "$(git --git-dir="$base/.git" rev-parse HEAD)" = "$origin"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "refs/experiments/$tag/$1")" = "$sha"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "$sha:jax_orchidee")" = 6219279e75803ed1d36847771e56e18689a55001
sha256sum -c checks.sha256
printf '%s  %s\n' "$sample" "$tp/sample.zip" \
  8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat/python" \
  d28ac08087fa4903ba495e427e0b20e8ef069410bf836a3af27d675ea9aeef0c "$out/r02/complete.json" | sha256sum -c -
hostname
date -u
uptime
free -m | head -2
grep Cpus_allowed_list /proc/self/status
awk '/MemAvailable:/ {good=$2>25000000} END{exit !good}' /proc/meminfo
lfs quota -u "$(id -un)" "$rt"
nvidia-smi
card=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '!seen && $2+0 < 8 && $3+0 == 0 {print $1;seen=1}')
[[ "$card" =~ ^[01]$ ]] || { echo "no free test card"; exit 75; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_BENCH_GIT="$sha" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_REPO_ROOT="$base" ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_OUTPUT_ROOT="$out"
export ORCHIDEE_REFERENCE_ROOT="$base/reference"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_ENABLE_COMPILATION_CACHE=false ORCHJAX_DISABLE_COMPILATION_CACHE=1
export CUDA_VISIBLE_DEVICES="$card" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.20
export TMPDIR="$out" XDG_CACHE_HOME="$out"
export PYTHONPATH="$wd:$base:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION JAX_COMPILATION_CACHE_DIR
lib="$compat/lib"
env="$rt/../.venvs/orcjax_gpu"
cuda="$rt/toolchains/cuda-runtime-compat-12.3.101-driver-545.23.08/usr/local/cuda-12.3"
nvcc="$env/lib/python3.11/site-packages/nvidia/cuda_nvcc"
export PATH="$nvcc/bin:$rt/toolchains/cuda-nvlink-12.6.85/bin:$PATH"
export LD_LIBRARY_PATH="$cuda/compat:$cuda/targets/x86_64-linux/lib:$env/lib/python3.11/site-packages/nvidia/cuda_cupti/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JAX_PLATFORMS=cuda CUDA_CACHE_DISABLE=1 XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc"
exec timeout -k 20s 480s taskset -c "$2" "$lib/ld-linux-x86-64.so.2" --library-path "$lib" \
    --argv0 "$env/bin/python" "$env/bin/python" -B -u -m research.monthly_coarse_graining.d16.device \
    "$tp/sample.zip" "$out/$1"
