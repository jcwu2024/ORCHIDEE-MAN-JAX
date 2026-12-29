#!/usr/bin/env bash
# D14 small checks only. No Slurm path, pooled environment changes or self-submission.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-sapling-8b333478
tp=$rt/transfer/$tag-trio
wp=$rt/worktrees/$tag
out=$rt/outputs/research/$tag-trio
old=$rt/transfer/hybrid-canopy-7fac24de
deps=$rt/transfer/hybrid-batch-581e58bf
compat=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1
test -z "${SLURM_JOB_ID:-}"
test "$(pwd -P)" = "$tp"
backend=${1:?backend}
id=${2:?two digits}
shift 2
[[ "$id" =~ ^[0-9]{2}$ ]]
if [[ "$backend" == cpu && $# == 3 ]]; then
    [[ "$1" != "$2" && "$1" != "$3" && "$2" != "$3" ]]
    lanes=(43 17 71)
elif [[ "$backend" == gpu && $# == 1 ]]; then
    lanes=(all)
else
    exit 2
fi
for c in "$@"; do [[ "$c" =~ ^[0-9]{1,3}$ ]]; done
for p in "$tp" "$wp" "$out" "$compat" "$old/data" "$old/evidence" "$deps/modules" "$tp/identity.txt"; do
    test -e "$p" && test "$(readlink -f "$p")" = "$p" || exit 2
done
read -r rev driver launcher entry < "$tp/identity.txt"
[[ "$rev" =~ ^[0-9a-f]{40}$ && "$driver" =~ ^[0-9a-f]{40}$ ]]
[[ "$launcher" =~ ^[0-9a-f]{64}$ && "$entry" =~ ^[0-9a-f]{64}$ ]]
printf '%s  %s\n' "$launcher" "$tp/sapling-trio.sh" "$entry" "$tp/sapling_trio.py" \
  8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat/python" \
  d3ee7efd2da283492d9e22d8cd789531b1cd96e8548dcc153143890469d4b06a "$old/data/shards.json" | sha256sum -c -
cd "$wp"
test "$rev" = b95c57ea90cfd3a25f1c911770b70e5c7f540c06
export TRIO_COMMIT="$driver"
test "$(git rev-parse HEAD)" = "$rev"
test "$(git rev-parse HEAD:jax_orchidee)" = 6219279e75803ed1d36847771e56e18689a55001
test -z "$(git status --porcelain)"
hostname
date -u
uptime
free -m | head -2
grep Cpus_allowed_list /proc/self/status
host=$(hostname -s)
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$old/evidence" ORCHIDEE_REFERENCE_ROOT="$old/evidence/reference"
export ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_BENCH_GIT="$rev" SAPLING_ENV="$backend"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$wp:$deps/modules:$deps/psutil-only"
export JAX_ENABLE_X64=1 JAX_ENABLE_COMPILATION_CACHE=false ORCHJAX_DISABLE_COMPILATION_CACHE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false TMPDIR="$out" XDG_CACHE_HOME="$out"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION JAX_COMPILATION_CACHE_DIR
lib="$compat/lib"
env="$rt/../.venvs/orcjax_cpu"
if [[ "$backend" == gpu ]]; then
    [[ "$host" == ibc13b02n04 || "$host" == gln01 ]]
    nvidia-smi
    card=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '!seen && $2+0 < 8 && $3+0 == 0 {print $1;seen=1}')
    [[ "$card" =~ ^[01]$ ]] || { echo "no unoccupied card"; exit 75; }
    export CUDA_VISIBLE_DEVICES="$card" XLA_CLIENT_MEM_FRACTION=0.25
    env="$rt/../.venvs/orcjax_gpu"
    cuda="$rt/toolchains/cuda-runtime-compat-12.3.101-driver-545.23.08/usr/local/cuda-12.3"
    nvcc="$env/lib/python3.11/site-packages/nvidia/cuda_nvcc"
    export PATH="$nvcc/bin:$rt/toolchains/cuda-nvlink-12.6.85/bin:$PATH"
    export LD_LIBRARY_PATH="$cuda/compat:$cuda/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export JAX_PLATFORMS=cuda CUDA_CACHE_DISABLE=1 XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc"
else
    [[ "$host" =~ ^ibtest0[1-4]$ && "$backend" == cpu ]]
    export JAX_PLATFORMS=cpu
fi
python=("$lib/ld-linux-x86-64.so.2" --library-path "$lib" --argv0 "$env/bin/python" "$env/bin/python")
pids=()
cores=("$@")
for i in "${!lanes[@]}";do
    key=trio-$backend-${lanes[$i]}-$id
    test ! -e "$out/$key" && test ! -e "$tp/log-$key.txt" || exit 3
done
for i in "${!lanes[@]}";do
    key=trio-$backend-${lanes[$i]}-$id
    (set -C;exec timeout -k 20s 540s taskset -c "${cores[$i]}" "${python[@]}" -B -u "$tp/sapling_trio.py" "$key" "${lanes[$i]}" > "$tp/log-$key.txt" 2>&1) &
    pids+=("$!")
done
rc=0
for i in "${!lanes[@]}";do
    status=0
    wait "${pids[$i]}" || status=$?
    echo "exit ${lanes[$i]} $status"
    tail -n 3 "$tp/log-trio-$backend-${lanes[$i]}-$id.txt"
    if [[ "$status" != 0 ]]; then rc=1;fi
done
date -u
exit "$rc"
