#!/usr/bin/env bash
# Probe: bash multisoil_node.sh TAG PLAN_SHA probe SERIES INDEX CPU
# Paid execution (preview only) takes an allocated CPU and SLURM_ARRAY_TASK_ID.
set -euo pipefail
umask 077
tag=$1
pin=$2
mode=$3
series=$4
[[ "$tag" =~ ^hybrid-multisoil-[0-9a-f]{8}$ && "$pin" =~ ^[0-9a-f]{64}$ ]]
[[ "$series" =~ ^[a-z][a-z0-9_-]{0,30}$ ]]
root=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
rt="$root/runtime"
tp="$rt/transfer/$tag"
wp="$rt/worktrees/$tag"
out="$rt/outputs/research/$tag"
deps="$rt/transfer/hybrid-batch-581e58bf"
compat="$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1"
launcher=$(readlink -f "$0")
plan="$tp/inputs/plan.json"
for dir in "$tp" "$wp" "$out" "$plan" "$compat/python" "$deps"; do
    test "$(readlink -f "$dir")" = "$dir"
done
test "$(pwd -P)" = "$tp"
printf '%s  %s\n' "$pin" "$plan" | sha256sum -c -
printf '%s  %s\n' 8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$compat/python" | sha256sum -c -
if [[ "$mode" == probe ]]; then
    test -z "${SLURM_JOB_ID:-}"
    [[ "$(hostname -s)" =~ ^(ib)?test0[1-4]$ ]]
    index=$5
    cpu=$6
    [[ "$index" =~ ^[01]$ ]]
else
    test "$mode" = batch
    [[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ && "$SLURM_CPUS_PER_TASK" == 1 ]]
    index=$SLURM_ARRAY_TASK_ID
    cpu=$(awk '/Cpus_allowed_list/{split($2,a,/[-,]/);print a[1]}' /proc/self/status)
fi
[[ "$index" =~ ^[0-9]{1,4}$ && "$cpu" =~ ^[0-9]{1,3}$ ]]
args=(--plan "$plan" --pin "$pin" --index "$index" --cpu "$cpu" --output "$out/$series")
if [[ -n "${D5_RESUME:-}" ]]; then
    [[ "$D5_RESUME" =~ ^[a-z][a-z0-9_-]{0,30}$ && "$D5_RESUME" != "$series" ]]
    args+=(--resume "$out/$D5_RESUME")
fi
cd "$wp"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD:jax_orchidee)" = 6219279e75803ed1d36847771e56e18689a55001
cmp "$launcher" research/monthly_coarse_graining/multisoil_node.sh
hostname
date -u
uptime
free -m | sed -n '1,2p'
grep Cpus_allowed_list /proc/self/status
export HOSTNAME=$(hostname -s)
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$wp" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export JAX_ENABLE_COMPILATION_CACHE=false TMPDIR="$out" XDG_CACHE_HOME="$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$deps/optax028:$deps/modules:$deps/psutil-only"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT
exec taskset -c "$cpu" "$compat/python" -B -u -m research.monthly_coarse_graining.multisoil_farm run "${args[@]}"
