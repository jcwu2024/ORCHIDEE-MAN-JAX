#!/usr/bin/env bash
# One free test-node process. No Slurm or full training entry.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-d17-20261231
tp=$rt/transfer/$tag
out=$rt/outputs/research/$tag
compat=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1
base=$rt/worktrees/hybrid-d15-20261230
deps=$rt/transfer/hybrid-batch-581e58bf
[[ "$#" == 4 && "$1" =~ ^r[0-9]{2}$ && "$2" =~ ^[0-9]{1,3}$ && "$3" =~ ^(route|cpu|gpu|input|forward|shape|scale|edge|relay|isolate|segment)$ && "$4" =~ ^[a-z0-9-]+$ ]]
wd="$tp/$1"
target="$out/$4"
[[ -z "${SLURM_JOB_ID:-}" && "$(pwd -P)" == "$wd" && ! -e "$target" ]]
host=$(hostname -s)
if [[ "$3" == gpu ]]; then
    [[ "$host" =~ ^(ibc13b02n04|gln01)$ ]]
else
    [[ "$host" =~ ^ibtest0[1-4]$ ]]
fi
for path in "$wd" "$out" "$base" "$compat" "$wd/registration.json";do
    [[ "$(readlink -f "$path")" == "$path" && -e "$path" ]]
done
read -r sha origin < identity.txt
[[ "$sha" =~ ^[a-f0-9]{40}$ && "$origin" == 6612ad70a58e62fa7a19625cf541330109a8c1fb ]]
test "$(git --git-dir="$base/.git" rev-parse HEAD)" = "$origin"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "refs/experiments/$tag/$1")" = "$sha"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "$sha:jax_orchidee")" = 6219279e75803ed1d36847771e56e18689a55001
sha256sum --quiet -c checks.sha256
printf '%s  %s\n' 8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat/python" | sha256sum -c -
date -u; hostname; uptime; free -m | head -2
grep Cpus_allowed_list /proc/self/status
lfs quota -u "$(id -un)" "$rt"
awk '/MemAvailable:/ {good=$2>24000000} END{exit !good}' /proc/meminfo
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_BENCH_GIT="$sha" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_REPO_ROOT="$base" ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_REFERENCE_ROOT="$base/reference"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_ENABLE_COMPILATION_CACHE=false ORCHJAX_DISABLE_COMPILATION_CACHE=1
export TMPDIR="$out" XDG_CACHE_HOME="$out"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
export PYTHONPATH="$wd:$base:$deps/optax028:$deps/modules:$deps/psutil-only"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION JAX_COMPILATION_CACHE_DIR
export JAX_PLATFORMS=cpu
run=(timeout -k 20s 600s nice -n 10 taskset -c "$2" "$compat/python" -B -u -m)
if [[ "$3" == route ]]; then
    exec "${run[@]}" research.monthly_coarse_graining.d17.route "$target"
fi
if [[ "$3" == cpu || "$3" == forward || "$3" == scale || "$3" == edge || "$3" == isolate || "$3" == segment ]];then
    run=(timeout -k 20s 600s taskset -c "$2" "$compat/python" -B -u -m)
fi
if [[ "$3" == gpu ]];then
    nvidia-smi
    card=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '!seen && $2+0 < 8 && $3+0 == 0 {print $1;seen=1}')
    [[ "$card" =~ ^[01]$ ]] || { echo "no idle GPU"; exit 75; }
    export CUDA_VISIBLE_DEVICES="$card" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.45
fi
if [[ "$3" == gpu || "$3" == shape || "$3" == relay ]];then
    export PYTHONPATH="$wd:$base:$deps/modules:$deps/psutil-only"
    lib="$compat/lib"
    env="$rt/../.venvs/orcjax_gpu"
    cuda="$rt/toolchains/cuda-runtime-compat-12.3.101-driver-545.23.08/usr/local/cuda-12.3"
    nvcc="$env/lib/python3.11/site-packages/nvidia/cuda_nvcc"
    export PATH="$nvcc/bin:$rt/toolchains/cuda-nvlink-bin:$rt/toolchains/cuda-nvlink-12.6.85/bin:$PATH"
    export LD_LIBRARY_PATH="$cuda/compat:$cuda/targets/x86_64-linux/lib:$env/lib/python3.11/site-packages/nvidia/cuda_cupti/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export JAX_PLATFORMS=cuda CUDA_CACHE_DISABLE=1 XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc"
    if [[ "$3" == shape || "$3" == relay ]];then
        export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
        unset XLA_FLAGS
    fi
    cores="$2"
    if [[ "$3" == relay ]];then cores="$2,$(($2+1))";fi
    run=(timeout -k 20s 480s taskset -c "$cores" "$lib/ld-linux-x86-64.so.2" --library-path "$lib" --argv0 "$env/bin/python" "$env/bin/python" -B -u -m)
fi
width=${D17_WIDTH:-16}
[[ "$width" =~ ^(2|4|8|16|32|64)$ ]]
exec "${run[@]}" research.monthly_coarse_graining.d17.smoke "$3" "$target" --width "$width"
