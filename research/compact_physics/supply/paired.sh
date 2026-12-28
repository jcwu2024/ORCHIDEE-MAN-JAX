#!/usr/bin/env bash
#SBATCH --job-name=paired-eight
#SBATCH --partition=cnall
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=paired-%j.out
#SBATCH --error=paired-%j.err
# Run inside the new research output directory. No scheduler submission here.
# Free: bash paired.sh check|recheck|surface REV PLAN QUOTA CPU
# Separate approval: sbatch <absolute paired.sh> study REV PLAN QUOTA STUDY
set -euo pipefail
umask 077
[[ $# == 5 ]]
mode=$1 rev=$2 plan=$3 quota=$4 last=$5
[[ $rev =~ ^[0-9a-f]{40}$ && $quota =~ ^[0-9a-f]{64}$ ]]
[[ $plan =~ ^[0-9a-f]{64}$ ]]
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-paired-${plan:0:12}
wp=$rt/worktrees/$tag
tp=$rt/transfer/$tag/payload
out=$rt/outputs/research/$tag
tool=$wp/research/compact_physics/supply/paired.sh
deps=$rt/transfer/hybrid-batch-581e58bf
py=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
[[ $(pwd -P) == "$out" ]]
script=$(sha256sum "$tool" | cut -d " " -f 1)
for p in "$rt" "$wp" "$tp" "$out" "$py" "$tool" "$tp/plan.json" "$tp/data" "$out/capacity-$quota.json" \
    "$deps/optax028" "$deps/modules" "$deps/psutil-only"; do
    [[ -e $p && $(readlink -f "$p") == "$p" ]]
done
printf '%s  %s\n' "$plan" "$tp/plan.json" "$script" "$tool" "$script" "$0" "$quota" "$out/capacity-$quota.json" \
    8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$py" | sha256sum -c -
[[ -x $py ]]
set --
case $mode in
    check|recheck|surface)
        [[ -z ${SLURM_JOB_ID:-} && $(hostname -s) =~ ^ibtest0[1-4]$ && $last =~ ^[0-9]{1,3}$ ]]
        cpu=$last
        ;;
    study|worker)
        [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} && $last =~ ^[0-9a-f]{64}$ ]]
        [[ $SLURM_JOB_PARTITION == cnall && $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 4 && $SLURM_CPUS_PER_TASK == 1 ]]
        printf '%s  %s\n' "$last" "$out/study.json" | sha256sum -c -
        if [[ $mode == study ]]; then
            exec srun --nodes=1 --ntasks=4 --cpus-per-task=1 --exact --cpu-bind=cores --kill-on-bad-exit=0 \
                bash "$tool" worker "$rev" "$plan" "$quota" "$last"
        fi
        [[ $SLURM_PROCID =~ ^[0-3]$ ]]
        cpu=$(awk '/Cpus_allowed_list/{split($2,a,/[-,]/);print a[1]}' /proc/self/status)
        set --
        ;;
    *) exit 2 ;;
esac
cd "$wp"
[[ $(git rev-parse HEAD) == "$rev" ]]
[[ $(git rev-parse HEAD:jax_orchidee) == 6219279e75803ed1d36847771e56e18689a55001 ]]
[[ $(git rev-parse HEAD:research/monthly_coarse_graining) == ccbc734ca4a3db133e661319df600a8e60f1081a ]]
[[ -z $(git status --porcelain --untracked-files=all) ]]
hostname
date -u
uptime
free -m
grep Cpus_allowed_list /proc/self/status
cat /proc/sys/vm/max_map_count
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$wp" ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_HYBRID_CAMPAIGN=expand_837c9fb5
export ORCHIDEE_DATA_ROOT="$tp/data" ORCHIDEE_REFERENCE_ROOT="$tp/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export TMPDIR="$out" XDG_CACHE_HOME="$out"
export JAX_COMPILATION_CACHE_DIR="$out/jit-$mode-${SLURM_PROCID:-0}"
export JAX_ENABLE_COMPILATION_CACHE=true ORCHJAX_DISABLE_COMPILATION_CACHE=0
export PYTHONPATH="$wp:$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION ORCHJAX_RETAIN_LOADED_LATER_BLOCK
run_case() {
    taskset -c "$cpu" "$py" -B -u -m research.compact_physics.supply.paired "$mode" --cpu "$cpu" \
        --code "$rev" --pin "$plan" --script "$script" --quota "$quota" "$@"
}
if [[ $mode == worker ]]; then
    # One process per attempt, even after an exception in this rank's first station.
    rc=0
    for slot in 0 1; do
        echo "paired rank=$SLURM_PROCID slot=$slot"
        run_case --slot "$slot" --evidence "$last" || rc=$?
    done
    exit "$rc"
fi
run_case
