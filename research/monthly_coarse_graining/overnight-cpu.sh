#!/usr/bin/env bash
#SBATCH --job-name=orchid-d14
#SBATCH --partition=cnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=09:59:00
#SBATCH --no-requeue
#SBATCH --output=overnight-%j.out
#SBATCH --error=overnight-%j.err
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-sapling-8b333478
tp=$rt/transfer/$tag
wp=$rt/worktrees/$tag
out=$rt/outputs/research/$tag
old=$rt/transfer/hybrid-canopy-7fac24de
deps=$rt/transfer/hybrid-batch-581e58bf
py=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
test "$(pwd -P)" = "$tp"
for p in "$tp" "$wp" "$out" "$tp/overnight-cpu.sh" "$tp/overnight.txt" "$py" "$old/data" "$old/evidence" \
    "$deps/optax028" "$deps/modules" "$deps/psutil-only" "$rt/outputs/research/hybrid-replicate-18ece7ee/seeds-01" \
    "$rt/outputs/research/hybrid-canopy-7fac24de/epoch-01"; do
    test -e "$p" && test "$(readlink -f "$p")" = "$p" || exit 2
done
read -r rev launcher < "$tp/overnight.txt"
[[ "$rev" =~ ^[a-f0-9]{40}$ && "$launcher" =~ ^[a-f0-9]{64}$ ]]
printf '%s  %s\n' "$launcher" "$tp/overnight-cpu.sh" \
    8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$py" \
    d3ee7efd2da283492d9e22d8cd789531b1cd96e8548dcc153143890469d4b06a "$old/data/shards.json" | sha256sum -c -
cmp "$tp/overnight-cpu.sh" "$wp/research/monthly_coarse_graining/overnight-cpu.sh"
if [[ "${1:-}" == check ]]; then
    [[ "$#" == 4 && "$(hostname -s)" =~ ^ibtest0[1-4]$ && "$2" =~ ^check-[0-9]{2}$ ]]
    [[ "$3" =~ ^[0-9]{1,3}$ && "$4" =~ ^[0-9]{1,3}$ ]]
    test -z "${SLURM_JOB_ID:-}"
    args=(check "$2" --cpus "$3" "$4")
else
    [[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "$SLURM_JOB_PARTITION" == cnall ]]
    [[ "$SLURM_JOB_NUM_NODES" == 1 && "$SLURM_NTASKS" == 1 && "$SLURM_CPUS_PER_TASK" == 6 ]]
    test -z "${SLURM_ARRAY_TASK_ID:-}"
    read -r trial pin origin action < "$tp/overnight-ready.txt"
    [[ "$trial" =~ ^check-[0-9]{2}$ && "$pin" =~ ^[a-f0-9]{64}$ && "$origin" == "$rev" ]]
    [[ "$action" == run || "$action" == resume ]]
    printf '%s  %s\n' "$pin" "$out/$trial/ready.json" | sha256sum -c -
    if [[ "$#" == 0 ]]; then
        exec srun --nodes=1 --ntasks=1 --cpus-per-task=6 --exact --cpu-bind=cores bash "$tp/overnight-cpu.sh" worker
    fi
    [[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ ]]
    export SAPLING_READY="$pin"
    args=("$action" "$trial")
fi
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
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_BENCH_GIT="$rev" SAPLING_PY="$py" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_REPO_ROOT="$old/evidence" ORCHIDEE_DATA_ROOT="$rt/data"
export ORCHIDEE_REFERENCE_ROOT="$old/evidence/reference" ORCHIDEE_OUTPUT_ROOT="$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu JAX_COMPILATION_CACHE_DIR="$out/cpu-jit"
export JAX_ENABLE_COMPILATION_CACHE=true ORCHJAX_DISABLE_COMPILATION_CACHE=0
export TMPDIR="$out" XDG_CACHE_HOME="$out"
export PYTHONPATH="$wp:$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION
exec "$py" -B -u -m research.monthly_coarse_graining.sapling_overnight "${args[@]}"
