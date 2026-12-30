#!/usr/bin/env bash
# D15 single-model checks. No Slurm entry. No writes to the training checkout or output.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-d15-20261230
tp=$rt/transfer/$tag-device
wp=$rt/worktrees/$tag
out=$rt/outputs/research/$tag-device
old=$rt/transfer/hybrid-canopy-7fac24de
deps=$rt/transfer/hybrid-batch-581e58bf
compat=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1
test -z "${SLURM_JOB_ID:-}"
# Version subdirectories keep earlier probes re-runnable.
here=$(pwd -P)
[[ "$here" =~ ^$tp/r[0-9]{2}$ && $# == 7 ]]
backend=$1
arm=$2
phase=$3
batch=$4
endpoint=$5
run=$6
cpu=$7
[[ "$backend" =~ ^(cpu|gpu|formal)$ && "$arm" =~ ^(base|prefix)$ && "$phase" =~ ^(P|A)$ ]]
[[ "$batch" =~ ^(3|8|16|32)$ && "$endpoint" =~ ^(pilot|P5)$ && "$run" =~ ^[0-9]{2}$ && "$cpu" =~ ^[0-9]{1,3}$ ]]
[[ "$phase" == A || "$endpoint" == pilot ]]
key=${here##*/}-$backend-$arm-$phase-$batch-$endpoint-$run
for p in "$here" "$wp" "$out" "$compat" "$old/data" "$old/evidence" "$deps/modules" "$here/identity.txt" "$here/checks.sha256"; do
    test -e "$p" && test "$(readlink -f "$p")" = "$p" || exit 2
done
test ! -e "$out/$key" && test ! -e "$out/$key.log" || exit 3
read -r rev driver trial pin < "$here/identity.txt"
[[ "$rev" =~ ^[0-9a-f]{40}$ && "$driver" =~ ^[0-9a-f]{40}$ && "$trial" =~ ^check-[0-9]{2}$ && "$pin" =~ ^[0-9a-f]{64}$ ]]
sha256sum -c checks.sha256
printf '%s  %s\n' "$pin" "$rt/outputs/research/$tag/$trial/ready.json" \
  8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat/python" \
  d3ee7efd2da283492d9e22d8cd789531b1cd96e8548dcc153143890469d4b06a "$old/data/shards.json" | sha256sum -c -
cd "$wp"
test "$(git rev-parse HEAD)" = "$rev"
test "$(git rev-parse HEAD:jax_orchidee)" = 6219279e75803ed1d36847771e56e18689a55001
host=$(hostname -s)
hostname
date -u
uptime
free -m | head -2
grep Cpus_allowed_list /proc/self/status
awk '/MemAvailable:/ {good=$2>25000000} END{exit !good}' /proc/meminfo
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$old/evidence" ORCHIDEE_REFERENCE_ROOT="$old/evidence/reference"
export ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_BENCH_GIT="$rev" D15_PROBE="$driver" D15_TRIAL="$trial" D15_APPROVAL="$pin"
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
    export LD_LIBRARY_PATH="$cuda/compat:$cuda/targets/x86_64-linux/lib:$env/lib/python3.11/site-packages/nvidia/cuda_cupti/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export JAX_PLATFORMS=cuda CUDA_CACHE_DISABLE=1 XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc"
else
    [[ "$host" =~ ^ibtest0[1-4]$ ]]
    export JAX_PLATFORMS=cpu
fi
py=("$lib/ld-linux-x86-64.so.2" --library-path "$lib" --argv0 "$env/bin/python" "$env/bin/python")
if [[ "$backend" == formal ]];then
    export PYTHONPATH="$wp:$deps/optax028:$deps/modules:$deps/psutil-only"
    py=("$compat/python")
fi
set -C
rc=0
timeout -k 20s 540s taskset -c "$cpu" "${py[@]}" -B -u "$here/d15_device.py" "$key" >"$out/$key.log" 2>&1 || rc=$?
tail -12 "$out/$key.log"
echo "exit $rc $key"
exit "$rc"
