#!/bin/bash
#SBATCH --job-name=orchid-d17-probe
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
#SBATCH --no-requeue
#SBATCH --output=d17-probe-%j.out
#SBATCH --error=d17-probe-%j.err
# Future bounded diagnostic only. No submission, allocation or formal training authorized by this script.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-d17-20261231
rel=research/monthly_coarse_graining/d17
out=$rt/outputs/research/$tag
base=$rt/worktrees/hybrid-d15-20261230
compat=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1
deps=$rt/transfer/hybrid-batch-581e58bf
wd=$(pwd -P)
rev=${wd##*/}
[[ "$rev" =~ ^r[0-9]{2}$ && "$wd" == "$rt/transfer/$tag/$rev" && -f registration.json ]]
read -r sha origin < identity.txt
[[ "$sha" =~ ^[a-f0-9]{40}$ && "$origin" == 6612ad70a58e62fa7a19625cf541330109a8c1fb ]]
test "$(git --git-dir="$base/.git" rev-parse HEAD)" = "$origin"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "refs/experiments/$tag/$rev")" = "$sha"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "$sha:jax_orchidee")" = 6219279e75803ed1d36847771e56e18689a55001
sha256sum --quiet -c checks.sha256
printf '%s  %s\n' \
    ccb540cf9be20cc45c4a0bd8aae559c525725b66d61d795881608a1dde1d59e1 "$out/cpu-01/small.json" \
    abd2339250fd1ef453068bcb79ca12c931528999a78b60e811e7377dfa480d79 "$out/routes/receipt.json" \
    8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat/python" | sha256sum -c -
env=$rt/../.venvs/orcjax_gpu
cuda=$rt/toolchains/cuda-runtime-compat-12.3.101-driver-545.23.08/usr/local/cuda-12.3
nvcc=$env/lib/python3.11/site-packages/nvidia/cuda_nvcc
lib=$compat/lib
for f in "$nvcc/bin/ptxas" "$rt/toolchains/cuda-nvlink-12.6.85/bin/nvlink" "$lib/ld-linux-x86-64.so.2" "$env/bin/python"; do
    test -x "$f"
done
if [[ "${1:-}" == check ]]; then
    [[ "$#" == 1 && -z "${SLURM_JOB_ID:-}" && "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    exit 0
fi
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "$SLURM_JOB_PARTITION" == gnall && "$SLURM_CPUS_PER_TASK" == 2 ]]
[[ "$SLURM_JOB_NUM_NODES" == 1 && "$SLURM_NTASKS" == 1 && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
[[ "$SLURM_CPUS_ON_NODE" -le 2 && "${SLURM_RESTART_COUNT:-0}" == 0 ]]
if [[ "$#" == 0 ]]; then
    scontrol show job -o "$SLURM_JOB_ID"
    export D17_END=$(( $(date +%s) + 1620 ))
    exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task=2 --gres=gpu:1 --cpu-bind=cores bash "$wd/$rel/v100.sh" worker
fi
[[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ && "$CUDA_VISIBLE_DEVICES" =~ ^[0-7]$ ]]
hostname;date -u;uptime;free -m |head -2
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv
awk '/MemAvailable:/ {good=$2>36000000} END{exit !good}' /proc/meminfo
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_BENCH_GIT="$sha" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_REPO_ROOT="$base" ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_REFERENCE_ROOT="$base/reference"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_ENABLE_COMPILATION_CACHE=false ORCHJAX_DISABLE_COMPILATION_CACHE=1
export TMPDIR="$out" XDG_CACHE_HOME="$out" PYTHONPATH="$wd:$base:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION JAX_COMPILATION_CACHE_DIR
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.75
export PATH="$nvcc/bin:$rt/toolchains/cuda-nvlink-bin:$rt/toolchains/cuda-nvlink-12.6.85/bin:$PATH"
export LD_LIBRARY_PATH="$cuda/compat:$cuda/targets/x86_64-linux/lib:$env/lib/python3.11/site-packages/nvidia/cuda_cupti/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JAX_PLATFORMS=cuda CUDA_CACHE_DISABLE=1 XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc"
py=("$lib/ld-linux-x86-64.so.2" --library-path "$lib" --argv0 "$env/bin/python" "$env/bin/python" -B -u)
for width in 16 2 32;do
    left=$((D17_END-$(date +%s)))
    if ((left<360)); then echo 'time reserve';break;fi
    if ((width==32));then
        "$compat/python" -B -c 'import json,sys
r=json.load(open(sys.argv[1]))
assert r.get("passed")==3 and r["agreement"]["matched"] and 0<r["memory"]["peak_bytes_in_use"]<9*1024**3' \
            "$out/gpu-$SLURM_JOB_ID-16/small.json" || { echo 'skip larger batch';break; }
    fi
    target=$out/gpu-$SLURM_JOB_ID-$width
    [[ ! -e "$target" ]]
    export D17_PROBE_WALL=$((left-35))
    timeout -k 15s "${left}s" "${py[@]}" -m research.monthly_coarse_graining.d17.smoke gpu "$target" --width "$width"
    [[ -s "$target/small.json" ]]
done
