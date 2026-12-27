#!/usr/bin/env bash
#SBATCH -J orchid-d9
#SBATCH --partition=cnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=atlas-%A_%a.out
#SBATCH --error=atlas-%A_%a.err
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-atlas-f5e254c1
tp=$rt/transfer/$tag
wp=$rt/worktrees/$tag
out=$rt/outputs/research/$tag
deps=$rt/transfer/hybrid-batch-581e58bf
py=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
for p in "$rt" "$tp" "$wp" "$out" "$py" "$tp/inputs" "$tp/identity.txt" "$tp/plan.json" "$tp/atlas.sh" "$deps/optax028" "$deps/modules" "$deps/psutil-only"; do
    test "$(readlink -f "$p")" = "$p"
done
test "$(pwd -P)" = "$tp"
read -r rev pin script < "$tp/identity.txt"
[[ "$rev" =~ ^[0-9a-f]{40}$ && "$pin" =~ ^[0-9a-f]{64}$ && "$script" =~ ^[0-9a-f]{64}$ ]]
printf '%s  %s\n' "$pin" "$tp/plan.json" "$script" "$tp/atlas.sh" 8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$py" | sha256sum -c -
if [[ "${1:-}" == probe ]]; then
    test -z "${SLURM_JOB_ID:-}"
    [[ "$(hostname -s)" =~ ^ibtest0[1-4]$ && "$2" =~ ^[0-9]{1,3}$ && "$3" =~ ^[1-9]$ ]]
    cpu=$2
    args=(probe --index 0 --probe "$3")
elif [[ "${1:-}" == worker ]]; then
    [[ "$SLURM_JOB_ID" =~ ^[0-9]+$ && "$SLURM_ARRAY_TASK_ID" =~ ^[0-9]{1,2}$ ]]
    [[ "$SLURM_CPUS_PER_TASK" == 1 && "$SLURM_JOB_PARTITION" == cnall && "$SLURM_JOB_NUM_NODES" == 1 && "$SLURM_NTASKS" == 1 ]]
    read -r expected approved < "$tp/probe.checked"
    [[ "$expected" = "$pin" && "$approved" =~ ^[0-9a-f]{64}$ ]]
    cpu=$(awk '/Cpus_allowed_list/{split($2,a,/[-,]/);print a[1]}' /proc/self/status)
    args=(full --index "$SLURM_ARRAY_TASK_ID")
else
    test "$#" = 0
    [[ "$SLURM_CPUS_PER_TASK" == 1 && "$SLURM_JOB_PARTITION" == cnall && "$SLURM_JOB_NUM_NODES" == 1 && "$SLURM_NTASKS" == 1 ]]
    [[ "$SLURM_ARRAY_TASK_ID" =~ ^[0-9]{1,2}$ && "$SLURM_ARRAY_TASK_ID" -lt 40 ]]
    exec srun --nodes=1 --ntasks=1 --cpus-per-task=1 --exact --cpu-bind=cores bash "$tp/atlas.sh" worker
fi
cd "$wp"
test "$(git rev-parse HEAD)" = "$rev"
test "$(git rev-parse HEAD:jax_orchidee)" = 6219279e75803ed1d36847771e56e18689a55001
test -z "$(git status --porcelain)"
cmp research/monthly_coarse_graining/atlas.sh "$tp/atlas.sh"
hostname
date -u
uptime
free -m | head -2
grep Cpus_allowed_list /proc/self/status
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$tp/inputs" ORCHIDEE_DATA_ROOT="$rt/data"
export ORCHIDEE_REFERENCE_ROOT="$tp/inputs/reference" ORCHIDEE_OUTPUT_ROOT="$out"
export ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu JAX_COMPILATION_CACHE_DIR="$out/jit"
export JAX_ENABLE_COMPILATION_CACHE=true ORCHJAX_DISABLE_COMPILATION_CACHE=0
export TMPDIR="$out" XDG_CACHE_HOME="$out"
export PYTHONPATH="$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION
exec taskset -c "$cpu" "$py" -B -u -m research.monthly_coarse_graining.atlas_remote "${args[@]}" --cpu "$cpu" --pin "$pin"
