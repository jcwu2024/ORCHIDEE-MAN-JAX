#!/usr/bin/env bash
# One process per task. Paid parameters are emitted by growth_farm preview.
set -euo pipefail
umask 077

tag=$1
name=$2
pin=$3
backend=$4
mode=$5
launcher=$(readlink -f "$0")
[[ "$tag" =~ ^[a-z][a-z0-9_-]{0,62}$ && "$name" =~ ^[a-z][a-z0-9_-]{0,62}$ ]]
[[ "$pin" =~ ^[a-f0-9]{64}$ && "$backend" =~ ^(cpu|gpu)$ ]]
root=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
rt="$root/runtime"
tp="$rt/transfer/$tag"
wp="$rt/worktrees/$tag"
out="$rt/outputs/research/$tag"
deps="$rt/transfer/hybrid-batch-581e58bf"
compat="$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1"
plan="$tp/$name.json"
for path in "$tp" "$tp/inputs" "$wp" "$out" "$plan" "$deps" "$compat" "$compat/python"; do
    test "$(readlink -f "$path")" = "$path"
done
test "$(pwd -P)" = "$tp"
printf '%s  %s\n' "$pin" "$plan" | sha256sum -c -
printf '%s  %s\n' 8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat/python" | sha256sum -c -
args=(--plan "$plan" --sha256 "$pin" --backend "$backend" --tag "$tag")
if [[ "$mode" == probe ]]; then
    test -z "${SLURM_JOB_ID:-}"
    if [[ "$backend" == cpu ]]; then
        [[ "$(hostname -s)" =~ ^(ib)?test0[1-4]$ ]]
    else
        [[ "$(hostname -s)" =~ ^(ibc13b02n04|gln01)$ ]]
    fi
    index=$6
    if [[ -n "${7:-}" ]]; then args+=(--limit "$7"); fi
else
    test "$mode" = batch
    [[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]]
    index=$SLURM_ARRAY_TASK_ID
fi
[[ "$index" =~ ^[0-9]{1,4}$ ]]

cd "$wp"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD:jax_orchidee)" = 6219279e75803ed1d36847771e56e18689a55001
cmp "$launcher" research/monthly_coarse_graining/growth_node.sh
hostname
date -u
uptime
free -m | sed -n '1,2p'
grep Cpus_allowed_list /proc/self/status
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$wp" JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_COMPILATION_CACHE=false TMPDIR="$out" XDG_CACHE_HOME="$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT
if [[ "$backend" == cpu ]]; then
    python=("$compat/python")
    export PYTHONPATH="$deps/optax028:$deps/modules:$deps/psutil-only"
    export JAX_PLATFORMS=cpu
else
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader
    if [[ "$mode" == probe ]]; then
        # Drain all rows. Closing the pipe on card 0 can SIGPIPE nvidia-smi on card 1.
        card=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F, '!seen && $2 + 0 < 8 && $3 + 0 == 0 {print $1; seen=1}')
        [[ "$card" =~ ^[0-9]+$ ]]
        export CUDA_VISIBLE_DEVICES="$card"
    else
        test -n "$CUDA_VISIBLE_DEVICES"
        [[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
    fi
    env="$root/.venvs/orcjax_gpu"
    lib="$compat/lib"
    python=("$lib/ld-linux-x86-64.so.2" --library-path "$lib" --argv0 "$env/bin/python" "$env/bin/python")
    cuda="$rt/toolchains/cuda-runtime-compat-12.3.101-driver-545.23.08/usr/local/cuda-12.3"
    nvcc="$env/lib/python3.11/site-packages/nvidia/cuda_nvcc"
    export PYTHONPATH="$deps/modules:$deps/psutil-only" JAX_PLATFORMS=cuda
    export PATH="$nvcc/bin:$rt/toolchains/cuda-nvlink-12.6.85/bin:$PATH"
    export LD_LIBRARY_PATH="$cuda/compat:$cuda/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc"
    export CUDA_CACHE_PATH="$out"
fi

exec "${python[@]}" -B -u -m research.monthly_coarse_graining.growth_farm dispatch \
    --index "$index" "${args[@]}"
