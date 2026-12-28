#!/usr/bin/env bash
#SBATCH --job-name=cm669r
#SBATCH --partition=cnall
#SBATCH --nodes=4
#SBATCH --ntasks=24
#SBATCH --ntasks-per-node=6
#SBATCH --cpus-per-task=1
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=census-%j.out
#SBATCH --error=census-%j.err
# From the independent campaign only. No submission or retry inside this entry.
set -euo pipefail
umask 077
[[ $# == 6 ]]
mode=$1 rev=$2 columns=$3 seconds=$4 prior=$5 last=$6
[[ $seconds =~ ^[0-9]+$ && $prior =~ ^[0-9]+$ ]]
[[ $rev =~ ^[0-9a-f]{40}$ && $columns =~ ^[0-9a-f]{64}$ ]]
plan=9c68b146f25098467cf26ef66726a2aa912821688b23a645061be6605ef4b4b4
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-669-${plan:0:12}
wp=$rt/worktrees/$tag-r1
tp=$rt/transfer/$tag
out=$rt/outputs/research/$tag-r1
tool=$wp/research/compact_physics/global_validation/recovery.sh
deps=$rt/transfer/hybrid-batch-581e58bf
py=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
[[ $(pwd -P) == "$out" ]]
script=$(sha256sum "$tool" | cut -d " " -f 1)
for p in "$rt" "$wp" "$tp" "$out" "$py" "$tool" "$tp/population.json" "$tp/decks.zip" "$tp/raw-01/receipt.json" \
    "$rt/data" "$rt/outputs/research/$tag/screen.json" "$deps/optax028" "$deps/modules" "$deps/psutil-only"; do
    [[ -e $p && $(readlink -f "$p") == "$p" ]]
done
printf '%s  %s\n' "$plan" "$tp/population.json" "$script" "$0" "$columns" "$tp/raw-01/receipt.json" \
    8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$py" | sha256sum -c --quiet -
[[ -x $py ]]
cd "$wp"
[[ $(git rev-parse HEAD) == "$rev" ]]
[[ $(git rev-parse HEAD:jax_orchidee) == 6219279e75803ed1d36847771e56e18689a55001 ]]
[[ $(git rev-parse HEAD:research/monthly_coarse_graining) == ccbc734ca4a3db133e661319df600a8e60f1081a ]]
if [[ $mode != worker ]]; then
    [[ -z $(git status --porcelain --untracked-files=all) ]]
    hostname; date -u; uptime; free -m; grep Cpus_allowed_list /proc/self/status
fi
case $mode in
    pilot|inspect|ready)
        [[ -z ${SLURM_JOB_ID:-} && $(hostname -s) =~ ^ibtest0[1-4]$ && $last =~ ^[0-9]{1,3}$ ]]
        cpu=$last
        proof=none
        if [[ $mode == ready ]]; then
            [[ -f "$out/first-accounting.txt" && "$prior" -gt 0 && "$seconds" -gt 0 ]]
        fi
        ;;
    study|worker)
        [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} && $last =~ ^[0-9a-f]{64}$ ]]
        [[ $SLURM_JOB_PARTITION == cnall && $SLURM_JOB_NUM_NODES == 4 && $SLURM_NTASKS == 24 && $SLURM_CPUS_PER_TASK == 1 ]]
        printf '%s  %s\n' "$last" "$out/ready.json" | sha256sum -c --quiet -
        if [[ $mode == study ]]; then
            cd "$out"
            end=$(scontrol show job -o "$SLURM_JOB_ID" | tr ' ' '\n' | sed -n 's/^EndTime=//p')
            [[ $end =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}$ ]]
            CENSUS_END=$(date -d "$end" +%s)
            export CENSUS_END
            [[ $((CENSUS_END-$(date +%s))) -le $seconds ]]
            exec srun --nodes=4 --ntasks=24 --ntasks-per-node=6 --cpus-per-task=1 --exact --cpu-bind=cores --kill-on-bad-exit=0 --wait="$seconds" \
                bash "$tool" worker "$rev" "$columns" "$seconds" "$prior" "$last"
        fi
        [[ $SLURM_PROCID =~ ^([0-9]|1[0-9]|2[0-3])$ ]]
        cpu=$(awk '/Cpus_allowed_list/{split($2,a,/[-,]/);print a[1]}' /proc/self/status)
        proof=$last
        ;;
    *) exit 2 ;;
esac
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$wp" ORCHIDEE_OUTPUT_ROOT="$out" ORCHIDEE_HYBRID_CAMPAIGN=expand_837c9fb5
export ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_REFERENCE_ROOT="$rt/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export TMPDIR="$out" XDG_CACHE_HOME="$out"
export JAX_COMPILATION_CACHE_DIR="$out/jit-$mode-${SLURM_PROCID:-0}"
export JAX_ENABLE_COMPILATION_CACHE=true ORCHJAX_DISABLE_COMPILATION_CACHE=0
export PYTHONPATH="$wp:$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION ORCHJAX_RETAIN_LOADED_LATER_BLOCK
exec taskset -c "$cpu" "$py" -B -u -m research.compact_physics.global_validation.recovery "$mode" \
    --code "$rev" --cpu "$cpu" --columns "$columns" --script "$script" --proof "$proof" --seconds "$seconds" --previous "$prior"
