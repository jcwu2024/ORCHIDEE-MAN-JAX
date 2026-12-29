#!/usr/bin/env bash
#SBATCH --job-name=orchid-d14-trio
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=00:14:00
#SBATCH --deadline=2026-12-30T04:55:00
#SBATCH --no-requeue
#SBATCH --output=gpu-trio-%j.out
#SBATCH --error=gpu-trio-%j.err
# One real G2 opportunity per seed, not the continuation of a training stream.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-sapling-8b333478
tp=$rt/transfer/$tag
td=$tp-gn
wp=$rt/worktrees/$tag
out=$rt/outputs/research/$tag
old=$rt/transfer/hybrid-canopy-7fac24de
deps=$rt/transfer/hybrid-batch-581e58bf
compat=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1
env=$rt/../.venvs/orcjax_gpu
cuda=$rt/toolchains/cuda-runtime-compat-12.3.101-driver-545.23.08/usr/local/cuda-12.3
nvcc=$env/lib/python3.11/site-packages/nvidia/cuda_nvcc
key=trio-gpu-all-90
host=$(hostname -s)
test "$(pwd -P)" = "$tp"
for p in "$tp" "$td" "$wp" "$out-gn" "$compat" "$td/identity.txt" "$td/sapling_trio.py" \
    "$tp/overnight-gpu.sh" "$old/data" "$old/evidence" "$deps/modules" "$out/check-01"; do
    test -e "$p" && test "$(readlink -f "$p")" = "$p" || exit 2
done
read -r rev driver launcher entry < "$td/identity.txt"
[[ "$rev" == b95c57ea90cfd3a25f1c911770b70e5c7f540c06 && "$driver" =~ ^[0-9a-f]{40}$ ]]
[[ "$launcher" =~ ^[0-9a-f]{64}$ && "$entry" =~ ^[0-9a-f]{64}$ ]]
printf '%s  %s\n' "$launcher" "$tp/overnight-gpu.sh" "$entry" "$td/sapling_trio.py" \
  8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat/python" \
  d3ee7efd2da283492d9e22d8cd789531b1cd96e8548dcc153143890469d4b06a "$old/data/shards.json" \
  446a863ed2accde1f07733e5167db64f06b05b3ecde55c58087fbbd84a26c5aa "$out/check-01/ready.json" \
  b52687e7bfa10fb6b84b427561fe1f2037a42f3b90123bc6880a0a8ff36c76a6 "$out/cpu-01/s43-intraday-G2/fit/batch-001.json" \
  575294006b8a9d1a22c8d42aa6d7c4c9609dc336d8f6088be0989feeb37f15a7 "$out/cpu-01/s17-intraday-G2/fit/batch-001.json" \
  e33f37874685b072890095606c025db7af1592c0ba4acc0f8a1edfd592c954fd "$out/cpu-01/s71-intraday-G2/fit/batch-001.json" | sha256sum -c -
test -x "$nvcc/bin/ptxas"
test -x "$env/bin/python"
test -d "$cuda/compat"
test ! -e "$out-gn/$key"
test ! -e "$td/$key-pmon.log"
test ! -e "$td/log-$key.txt"
if [[ "${1:-}" == check ]]; then
    [[ "$#" == 1 && -z "${SLURM_JOB_ID:-}" && "$host" =~ ^ibtest0[1-4]$ ]]
    cd "$wp"
    test "$(git rev-parse HEAD)" = "$rev"
    test -z "$(git status --porcelain)"
    "$compat/python" -B - "$td" "$out-trio" <<'PY'
from pathlib import Path
import hashlib,json,sys
assert __debug__
td,old=map(Path,sys.argv[1:])
sys.path.insert(0,str(td))
import sapling_trio as entry
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
for s in entry.CONTROL:
    base=old/f"trio-cpu-{s}-01"
    assert digest(base/"run.json")==read(base/"complete.json")["report"]
    r=read(base/"run.json")
    assert r["runtime"]["ready"]==entry.READY and r["control"][str(s)]==entry.CONTROL[s]
    assert r["runtime"]["git"]==entry.BASE and r["batch_report"]["step_count"]==[1]
    assert r["batch_report"]["segments"][-1]["clock"]==876000
    print(s,r["batch"]["sites"],r["batch_report"]["end_count"])
print("validated",entry.BASE,digest(td/"sapling_trio.py"))
PY
    exit 0
fi
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "$SLURM_JOB_PARTITION" == gnall && "$SLURM_CPUS_PER_TASK" == 2 ]]
[[ "$SLURM_JOB_NUM_NODES" == 1 && "$SLURM_NTASKS" == 1 && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
[[ "$host" != ibc13b02n04 && "$host" =~ ^ibc13b0[23]n[0-9]{2}$ ]]
test -f "$td/submit-once"
if [[ "$#" == 0 ]]; then
    scontrol show job -o "$SLURM_JOB_ID"
    export SAPLING_JOB_GPU="${SLURM_JOB_GPUS:-}"
    exec srun --nodes=1 --ntasks=1 --cpus-per-task=2 --gres=gpu:1 --exact --cpu-bind=cores bash "$tp/overnight-gpu.sh" worker
fi
[[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ ]]
export SAPLING_GPU_INDEX="${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:-${SAPLING_JOB_GPU:-}}}"
[[ "$SAPLING_GPU_INDEX" =~ ^[0-7]$ && "$CUDA_VISIBLE_DEVICES" =~ ^[0-7]$ ]]
cd "$wp"
test "$(git rev-parse HEAD)" = "$rev"
test "$(git rev-parse HEAD:jax_orchidee)" = 6219279e75803ed1d36847771e56e18689a55001
test -z "$(git status --porcelain)"
hostname
date -u
uptime
free -m | head -2
grep Cpus_allowed_list /proc/self/status
lfs quota -u "$(id -un)" "$rt"
echo "job $SLURM_JOB_ID device $SAPLING_GPU_INDEX visible $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$old/evidence" ORCHIDEE_REFERENCE_ROOT="$old/evidence/reference"
export ORCHIDEE_OUTPUT_ROOT="$out-gn" ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_BENCH_GIT="$rev" SAPLING_ENV=gpu TRIO_COMMIT="$driver" SAPLING_RESERVED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$wp:$deps/modules:$deps/psutil-only"
export JAX_ENABLE_X64=1 JAX_ENABLE_COMPILATION_CACHE=false ORCHJAX_DISABLE_COMPILATION_CACHE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false TMPDIR="$out-gn" XDG_CACHE_HOME="$out-gn"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION JAX_COMPILATION_CACHE_DIR
export XLA_CLIENT_MEM_FRACTION=0.25
export PATH="$nvcc/bin:$rt/toolchains/cuda-nvlink-12.6.85/bin:$PATH"
export LD_LIBRARY_PATH="$cuda/compat:$cuda/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JAX_PLATFORMS=cuda CUDA_CACHE_DISABLE=1 XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc"
lib=$compat/lib
set -C
nvidia-smi pmon -i "$SAPLING_GPU_INDEX" -s um -d 1 -o DT > "$td/$key-pmon.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
code=0
timeout -k 15s 690s "$lib/ld-linux-x86-64.so.2" --library-path "$lib" --argv0 "$env/bin/python" \
    "$env/bin/python" -B -u "$td/sapling_trio.py" "$key" all > "$td/log-$key.txt" 2>&1 || code=$?
tail -n 6 "$td/log-$key.txt"
date -u
echo "exit $code"
exit "$code"
