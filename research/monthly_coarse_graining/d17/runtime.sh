#!/usr/bin/env bash
# Sourced by the public D17 entry points. No user Python, inherited libraries,
# separate reference tree, pre-existing experiment checkout or system CUDA.
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-d17-20261231
rel=research/monthly_coarse_graining/d17
out=$rt/outputs/research/$tag
tp=$rt/transfer/$tag
shared=$tp/shared-v1
envroot=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/.venvs/orcjax_gpu
cuda=$rt/toolchains/cuda-runtime-compat-12.3.101-driver-545.23.08/usr/local/cuda-12.3
nvcc=$envroot/lib/python3.11/site-packages/nvidia/cuda_nvcc
nvlink=$rt/toolchains/cuda-nvlink-12.6.85/bin
lib=$shared/lib
wd=$(pwd -P)
rev=${wd##*/}
[[ "$rev" =~ ^r[0-9]{2}$ && "$wd" == "$tp/$rev" && -f registration.json ]]
read -r sha archive <identity.txt
[[ "$sha" =~ ^[a-f0-9]{40}$ && "$archive" =~ ^src-[a-f0-9]{64}\.zip$ ]]
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "refs/experiments/$tag/$rev")" = "$sha"
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "$sha:jax_orchidee")" = 6219279e75803ed1d36847771e56e18689a55001
for f in "$nvcc/bin/ptxas" "$nvlink/nvlink" "$lib/ld-linux-x86-64.so.2" "$envroot/bin/python";do test -x "$f";done
for p in "$out" "$wd" "$shared" "$shared/$archive" "$wd/registration.json";do
    [[ -e "$p" && "$(readlink -f "$p")" == "$p" ]]
done
test -w "$out"
sha256sum --quiet -c checks.sha256

d17_host(){
    hostname;date -u;uptime;free -m|head -2
    grep Cpus_allowed_list /proc/self/status
    lfs quota -u "$(id -un)" "$rt"
    awk '/MemAvailable:/ {good=$2>24000000} END{exit !good}' /proc/meminfo
}
d17_devices(){
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv
    nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
}
d17_idle(){
    local card processes
    d17_devices
    processes=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
    card=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' -v busy="$processes" '!found && $3+0 < 8 && $4+0 == 0 && index(busy,$2)==0 {print $1;found=1}')
    [[ "$card" =~ ^[01]$ ]] || { echo 'no free GPU'; return 75; }
    export CUDA_VISIBLE_DEVICES="$card"
}
d17_env(){
    local backend=$1
    local -a gpu=()
    if [[ $backend == cuda ]];then
        [[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-7]$ ]]
        gpu=(CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.75
             LD_LIBRARY_PATH="$cuda/compat:$cuda/targets/x86_64-linux/lib:$envroot/lib/python3.11/site-packages/nvidia/cuda_cupti/lib"
             CUDA_CACHE_DISABLE=1 XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc")
    else
        [[ $backend == cpu ]]
        gpu=(CUDA_VISIBLE_DEVICES="")
    fi
    py=(/usr/bin/env -i HOME="$HOME" USER="$USER" LANG=C LC_ALL=C PYTHONUTF8=1
        PATH="$nvcc/bin:$nvlink:/usr/bin:/bin" ORCHIDEE_BENCH_GIT="$sha" ORCHIDEE_REPO_ROOT="$shared/$archive"
        ORCHIDEE_OUTPUT_ROOT="$out" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        TMPDIR="$out" XDG_CACHE_HOME="$out" JAX_ENABLE_X64=1 JAX_ENABLE_COMPILATION_CACHE=false
        ORCHJAX_DISABLE_COMPILATION_CACHE=1 JAX_PLATFORMS="$backend" "${gpu[@]}"
        GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
        SLURM_JOB_ID="${SLURM_JOB_ID:-}" SLURM_JOB_PARTITION="${SLURM_JOB_PARTITION:-}"
        "$lib/ld-linux-x86-64.so.2" --library-path "$lib" --argv0 "$envroot/bin/python" "$envroot/bin/python"
        -I -B -u -X utf8 "$wd/$rel/entry.py")
}
d17_allocated(){
    [[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "$SLURM_JOB_PARTITION" == gnall && "$SLURM_CPUS_PER_TASK" == 4 ]]
    [[ "$SLURM_JOB_NUM_NODES" == 1 && "$SLURM_NTASKS" == 1 && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
    [[ "$SLURM_CPUS_ON_NODE" -le 4 && "${SLURM_RESTART_COUNT:-0}" == 0 ]]
}
