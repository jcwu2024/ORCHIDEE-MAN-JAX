#!/usr/bin/env bash
#SBATCH --job-name=orchid-d15
#SBATCH --partition=cnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=2-23:50:00
#SBATCH --no-requeue
#SBATCH --output=d15-%j.out
#SBATCH --error=d15-%j.err
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-d15-20261230
tp=$rt/transfer/$tag
wp=$rt/worktrees/$tag
out=$rt/outputs/research/$tag
old=$rt/transfer/hybrid-canopy-7fac24de
deps=$rt/transfer/hybrid-batch-581e58bf
py=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
canopy=$rt/transfer/hybrid-replicate-18ece7ee/prescribed.zip
test "$(pwd -P)" = "$tp"
for p in "$tp" "$wp" "$out" "$tp/train-d15.sh" "$tp/identity.txt" "$py" "$old/data" "$old/evidence" \
    "$deps/optax028" "$deps/modules" "$deps/psutil-only" "$canopy"; do
    test -e "$p" && test "$(readlink -f "$p")" = "$p" || exit 2
done
read -r rev launcher < "$tp/identity.txt"
[[ "$rev" =~ ^[a-f0-9]{40}$ && "$launcher" =~ ^[a-f0-9]{64}$ ]]
printf '%s  %s\n' "$launcher" "$tp/train-d15.sh" \
    8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$py" \
    70f11510e6812083cc6d8dcf608cda4627f3d26d631b0657b0e03ff6eaf5e9b8 "$canopy" \
    d3ee7efd2da283492d9e22d8cd789531b1cd96e8548dcc153143890469d4b06a "$old/data/shards.json" | sha256sum -c -
cmp "$tp/train-d15.sh" "$wp/research/monthly_coarse_graining/train-d15.sh"
if [[ "${1:-}" == check ]]; then
    [[ "$#" == 3 && "$(hostname -s)" =~ ^ibtest0[1-4]$ && "$2" =~ ^check-[0-9]{2}$ ]]
    [[ "$3" =~ ^[0-9]{1,3}$ && -z "${SLURM_JOB_ID:-}" && ! -e "$out/$2" ]]
    export D15_CPU="$3"
    run="$2"
else
    [[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "$SLURM_JOB_PARTITION" == cnall ]]
    [[ "$SLURM_JOB_NUM_NODES" == 1 && "$SLURM_NTASKS" == 1 && "$SLURM_CPUS_PER_TASK" == 1 ]]
    test -z "${SLURM_ARRAY_TASK_ID:-}"
    test "$(readlink -f "$tp/approved.txt")" = "$tp/approved.txt"
    read -r trial pin origin action allowance < "$tp/approved.txt"
    [[ "$trial" =~ ^check-[0-9]{2}$ && "$pin" =~ ^[a-f0-9]{64}$ && "$origin" == "$rev" ]]
    [[ "$action" == new || "$action" == resume ]]
    [[ "$allowance" =~ ^[0-9]+$ && "$allowance" -le 259200 ]]
    printf '%s  %s\n' "$pin" "$out/$trial/ready.json" | sha256sum -c -
    if [[ "$#" == 0 ]]; then
        test -f "$tp/submitted-$action"
        test "$(cat "$tp/submitted-$action")" = "$rev $pin"
        export D15_END=$(( $(date +%s) + allowance - 120 ))
        exec srun --nodes=1 --ntasks=1 --cpus-per-task=1 --exact --cpu-bind=cores bash "$tp/train-d15.sh" worker
    fi
    [[ "$#" == 1 && "$1" == worker && "$SLURM_STEP_ID" =~ ^[0-9]+$ && "$D15_END" =~ ^[0-9]+$ ]]
    export D15_TRIAL="$trial" D15_APPROVAL="$pin" D15_ACTION="$action"
    D15_CPU="$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)"
    [[ "$D15_CPU" =~ ^[0-9]+$ ]]
    export D15_CPU
    run=train-01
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
export ORCHIDEE_BENCH_GIT="$rev" ORCHIDEE_HYBRID_CAMPAIGN=atlas_f5e254c1
export ORCHIDEE_REPO_ROOT="$old/evidence" ORCHIDEE_DATA_ROOT="$rt/data"
export ORCHIDEE_REFERENCE_ROOT="$old/evidence/reference" ORCHIDEE_OUTPUT_ROOT="$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu JAX_COMPILATION_CACHE_DIR="$out/cpu-jit"
export JAX_ENABLE_COMPILATION_CACHE=true ORCHJAX_DISABLE_COMPILATION_CACHE=0
export TMPDIR="$out" XDG_CACHE_HOME="$out"
export PYTHONPATH="$wp:$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION
exec taskset -c "$D15_CPU" "$py" -B -u -m research.monthly_coarse_graining.d15_run "$run"
