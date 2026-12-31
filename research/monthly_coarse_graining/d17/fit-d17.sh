#!/bin/bash
#SBATCH --job-name=orchid-d17-fit
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=03:59:00
#SBATCH --no-requeue
#SBATCH --output=d17-fit-%j.out
#SBATCH --error=d17-fit-%j.err
# One separately authorized D17 epoch, from a fresh seed or its own sealed prefix.
# With no allocation, "check" only inspects dependencies on a free CPU test host.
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
    abd2339250fd1ef453068bcb79ca12c931528999a78b60e811e7377dfa480d79 "$out/routes/receipt.json" \
    8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat/python" | sha256sum -c -
env=$rt/../.venvs/orcjax_gpu
cuda=$rt/toolchains/cuda-runtime-compat-12.3.101-driver-545.23.08/usr/local/cuda-12.3
nvcc=$env/lib/python3.11/site-packages/nvidia/cuda_nvcc
lib=$compat/lib
for f in "$nvcc/bin/ptxas" "$rt/toolchains/cuda-nvlink-12.6.85/bin/nvlink" "$lib/ld-linux-x86-64.so.2" "$env/bin/python"; do
    test -x "$f"
done
target=$out/fit-01
for path in "$wd" "$out" "$base" "$compat" "$wd/registration.json"; do
    [[ -e "$path" && "$(readlink -f "$path")" == "$path" ]]
done
[[ ! -L "$target" && -w "$out" ]]
cd "$wd"
if [[ "${1:-}" == check ]]; then
    [[ "$#" == 1 && -z "${SLURM_JOB_ID:-}" && "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
    verify=1
else
    verify=0
    [[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "$SLURM_JOB_PARTITION" == gnall && "$SLURM_CPUS_PER_TASK" == 4 ]]
    [[ "$SLURM_JOB_NUM_NODES" == 1 && "$SLURM_NTASKS" == 1 && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
    [[ "$SLURM_CPUS_ON_NODE" -le 4 && "${SLURM_RESTART_COUNT:-0}" == 0 ]]
    if [[ "$#" == 0 ]]; then
        scontrol show job -o "$SLURM_JOB_ID"
        exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --cpu-bind=cores bash "$wd/$rel/fit-d17.sh" worker
    fi
    [[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ && "$CUDA_VISIBLE_DEVICES" =~ ^[0-7]$ ]]
fi
hostname;date -u;uptime;free -m |head -2
grep Cpus_allowed_list /proc/self/status
lfs quota -u "$(id -un)" "$rt"
if (( !verify ));then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv
fi
awk '/MemAvailable:/ {good=$2>24000000} END{exit !good}' /proc/meminfo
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
if (( verify ));then
    export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
    unset XLA_FLAGS
fi
entry=research.monthly_coarse_graining.d17.train
"${py[@]}" - <<'PY'
import os
import sys
from pathlib import Path
import jax, jaxlib, jax_orchidee
from research.monthly_coarse_graining.d17 import engine,plan,route,source,split,train
assert Path(train.__file__).resolve().parent == Path.cwd()/"research/monthly_coarse_graining/d17"
assert Path(jax_orchidee.__file__).resolve().parents[1] == Path(os.environ["ORCHIDEE_REPO_ROOT"])
assert jax.__version__ == jaxlib.__version__ == "0.4.38" and jax.config.jax_enable_x64
assert engine.SEED == 101 and source.RELEASE == split.sha((route.OUT/"routes"/"receipt.json").read_bytes())
assert len(split.groups()["validation"]) == 67
assert len(plan.population()) == 5350 and plan.describe(plan.population(),16,0)["tail"] == 6
print("pinned",sys.executable,train.__file__,jax.__version__,plan.describe(plan.population(),16,0))
PY
if (( verify ));then
    exec "${py[@]}" -m "$entry" --help
fi
exec "${py[@]}" -m "$entry" "$target" --batch 16 --evaluation-batch 16 --readers 2 --through-epoch 1
