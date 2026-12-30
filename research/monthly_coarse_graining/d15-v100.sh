#!/bin/bash
#SBATCH --job-name=orchid-d15-v100
#SBATCH --partition=gnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
#SBATCH --no-requeue
#SBATCH --output=v100-%j.out
#SBATCH --error=v100-%j.err
# Isolated replay only. No dependency on a future training endpoint.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-d15-20261230
tp=$rt/transfer/$tag-device
src=$tp/r05
wp=$rt/worktrees/$tag
out=$rt/outputs/research/$tag-device
old=$rt/transfer/hybrid-canopy-7fac24de
deps=$rt/transfer/hybrid-batch-581e58bf
compat=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1
env=$rt/../.venvs/orcjax_gpu
cuda=$rt/toolchains/cuda-runtime-compat-12.3.101-driver-545.23.08/usr/local/cuda-12.3
nvcc=$env/lib/python3.11/site-packages/nvidia/cuda_nvcc
test "$(pwd -P)" = "$tp"
host=$(hostname -s)
for f in "$tp" "$src" "$wp" "$out" "$old/data" "$old/evidence" "$deps/modules" "$deps/psutil-only" \
    "$tp/d15-v100.sh" "$src/identity.txt" "$src/checks.sha256" "$compat" "$rt/outputs/research/$tag/check-02"; do
    test -e "$f" && test "$(readlink -f "$f")" = "$f" || exit 2
done
read -r rev driver trial pin < "$src/identity.txt"
test "$rev" = 6612ad70a58e62fa7a19625cf541330109a8c1fb
test "$trial" = check-02
test "$pin" = fcc484d024d6403486d41507e1467159fd1e28e5cc529605624258b71bc139f8
[[ "$driver" =~ ^[0-9a-f]{40}$ ]]
(cd "$src" && sha256sum -c checks.sha256)
cmp "$tp/d15-v100.sh" "$src/d15-v100.sh"
for mode in base prefix;do
    test ! -e "$out/r03-gpu-$mode-A-8-pilot-01/complete.json"
done
printf '%s  %s\n' \
  906b8d6b01ebfe09fc86a214683ef398867ea2ee8f07e7dd2cfec5d548c1998d "$out/r03-gpu-base-A-8-pilot-01/failure.json" \
  2df58456592cdf45cb9c2254f2cc089d6450497db0cb8970c2579e3cea117ddf "$out/r03-gpu-prefix-A-8-pilot-01/failure.json" | sha256sum -c -
test "$(readlink -f "$src/cpu-pin.txt")" = "$src/cpu-pin.txt"
read -r D15_RAIN < "$src/cpu-pin.txt"
[[ "$D15_RAIN" =~ ^[0-9a-f]{64}$ ]]
export D15_RAIN
printf '%s  %s\n' \
  d7376f477af52af228a4090209312fa42ff3fb5fb4f44f3adf506bf864e85cc5 "$out/r03-gpu-base-P-8-pilot-01/run.json" \
  9a6cfc455c48fbe67986cc19a4de6dd202fb5a2b1aa93745b414a2f0f6517ce6 "$out/r03-gpu-prefix-P-8-pilot-01/run.json" \
  "$D15_RAIN" "$out/r05-cpu-base-P-32-pilot-01/run.json" | sha256sum -c -
printf '%s  %s\n' "$pin" "$rt/outputs/research/$tag/$trial/ready.json" \
  8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat/python" \
  d3ee7efd2da283492d9e22d8cd789531b1cd96e8548dcc153143890469d4b06a "$old/data/shards.json" | sha256sum -c -
test -x "$env/bin/python"
test -x "$nvcc/bin/ptxas"
test -x "$rt/toolchains/cuda-nvlink-12.6.85/bin/nvlink"
test -d "$cuda/compat"
(
    cd "$wp"
    test "$(git rev-parse HEAD)" = "$rev"
    test "$(git rev-parse HEAD:jax_orchidee)" = 6219279e75803ed1d36847771e56e18689a55001
    git diff-files --quiet
    git diff-index --cached --quiet HEAD --
    test -z "$(git ls-files --others --exclude-standard)"
)
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export ORCHIDEE_REPO_ROOT="$old/evidence" ORCHIDEE_REFERENCE_ROOT="$old/evidence/reference"
export ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_BENCH_GIT="$rev" D15_PROBE="$driver" D15_TRIAL="$trial" D15_APPROVAL="$pin"
export PYTHONPATH="$wp:$deps/modules:$deps/psutil-only"
export JAX_ENABLE_X64=1 JAX_ENABLE_COMPILATION_CACHE=false ORCHJAX_DISABLE_COMPILATION_CACHE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false TMPDIR="$out" XDG_CACHE_HOME="$out"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION JAX_COMPILATION_CACHE_DIR
export PATH="$nvcc/bin:$rt/toolchains/cuda-nvlink-12.6.85/bin:$PATH"
export LD_LIBRARY_PATH="$cuda/compat:$cuda/targets/x86_64-linux/lib:$env/lib/python3.11/site-packages/nvidia/cuda_cupti/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
lib=$compat/lib
py=("$lib/ld-linux-x86-64.so.2" --library-path "$lib" --argv0 "$env/bin/python" "$env/bin/python" -B -u)
if [[ "${1:-}" == check ]]; then
    [[ "$#" == 1 && -z "${SLURM_JOB_ID:-}" && "$host" =~ ^ibtest0[1-4]$ ]]
    test ! -e "$src/submitted-01"
    cd "$wp"
    export JAX_PLATFORMS=cpu
    "${py[@]}" "$src/d15_reserved.py" check "$out" A
    "${py[@]}" "$src/d15_reserved.py" check "$out" P
    "${py[@]}" - "$src" "$wp" <<'PY'
import sys
from pathlib import Path
src,wp=map(Path,sys.argv[1:])
sys.path.insert(0,str(src))
import d15_device
jax=d15_device.load_jax()
import jaxlib,optax,jax_orchidee,d15_prefix,d15_reserved,d15_interval
from research.monthly_coarse_graining import d15_plan as plan
assert __debug__ and (jax.__version__,jaxlib.__version__,optax.__version__)==("0.4.38","0.4.38","0.2.5")
assert jax.config.jax_enable_x64 and Path(jax_orchidee.__file__).resolve().parents[1]==wp
assert all(Path(m.__file__).resolve().parent==src for m in (d15_device,d15_prefix,d15_interval,d15_reserved))
assert all(plan.schedule(k)[0].batch==8 for k in ("A1","P1"))
print("D15 reserved checks",sys.executable,jax_orchidee.__file__,plan.INIT)
PY
    exit 0
fi
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "$SLURM_JOB_PARTITION" == gnall && "$SLURM_CPUS_PER_TASK" == 2 ]]
[[ "$SLURM_JOB_NUM_NODES" == 1 && "$SLURM_NTASKS" == 1 && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
[[ "$host" =~ ^ibc13b0[23]n[0-9]{2}$ && "$host" != ibc13b02n04 ]]
test "$(cat "$src/submitted-01")" = "$driver $(sha256sum "$src/checks.sha256" | cut -d' ' -f1)"
if [[ "$#" == 0 ]]; then
    scontrol show job -o "$SLURM_JOB_ID"
    export D15_JOB_GPU="${SLURM_JOB_GPUS:-}" D15_END=$(( $(date +%s) + 1640 ))
    exec srun --nodes=1 --ntasks=1 --cpus-per-task=2 --gres=gpu:1 --exact --cpu-bind=cores bash "$tp/d15-v100.sh" worker
fi
[[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ ]]
index="${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:-$D15_JOB_GPU}}"
[[ "$index" =~ ^[0-7]$ && "$CUDA_VISIBLE_DEVICES" =~ ^[0-7]$ ]]
hostname
date -u
uptime
free -m | head -2
grep Cpus_allowed_list /proc/self/status
lfs quota -u "$(id -un)" "$rt"
echo "job $SLURM_JOB_ID device $index visible $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu,driver_version --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv
export D15_RESERVED="$SLURM_JOB_ID" JAX_PLATFORMS=cuda CUDA_CACHE_DISABLE=1 XLA_CLIENT_MEM_FRACTION=0.75
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc"
cd "$wp"
set -C
# NVML can expose a single cgroup-local index even when Slurm reports
# the physical ordinal. Resolve the visible device before sampling.
visible=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)
if [[ "$visible" =~ ^[0-7]$ ]]; then index=$visible;fi
nvidia-smi pmon -i "$index" -s um -d 1 -o DT > "$src/pmon-$SLURM_JOB_ID.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
failed=0
probe() {
    local mode="$1" phase="$2" width="$3" key="r05-gpu-$1-$2-$3-pilot-01" rc=0
    local limit=$(( D15_END - $(date +%s) ))
    if (( limit < 230 )); then echo "skip reserve $key";return;fi
    if (( limit > 875 )); then limit=875;fi
    test ! -e "$out/$key" && test ! -e "$out/$key.log" || exit 3
    if ! awk -v n="$width" '/MemAvailable:/ {good=$2>(12000000+400000*n)} END{exit !good}' /proc/meminfo; then
        echo "skip host memory $key";failed=1;return
    fi
    echo "launch $key $(date +%s)"
    timeout -k 15s "${limit}s" "${py[@]}" "$src/d15_device.py" "$key" > "$out/$key.log" 2>&1 || rc=$?
    tail -2 "$out/$key.log" | cut -c1-256
    echo "exit $key $rc $(date +%s)"
    if [[ "$rc" != 0 || ! -f "$out/$key/complete.json" ]]; then failed=1;fi
}
for phase in A P; do
    probe base "$phase" 8
    probe prefix "$phase" 8
done
for phase in A P; do
    mode=$("${py[@]}" "$src/d15_reserved.py" choose "$out" "$phase") || { failed=1;continue; }
    echo "expand $phase $mode"
    if [[ "$mode" == none ]];then failed=1;continue;fi
    [[ "$mode" == base || "$mode" == prefix ]]
    probe "$mode" "$phase" 16
    if [[ -f "$out/r05-gpu-$mode-$phase-16-pilot-01/complete.json" ]]; then
        probe "$mode" "$phase" 32
    fi
done
echo "measured $SLURM_JOB_ID $(date +%s) failed $failed"
exit "$failed"
