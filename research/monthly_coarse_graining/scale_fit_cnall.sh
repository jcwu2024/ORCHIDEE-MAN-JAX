#!/usr/bin/env bash
#SBATCH -J hybrid-m48
#SBATCH --partition=cnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH -o scale-%j.out
#SBATCH -e scale-%j.err
# C1 portable replay. A separate free probe must pass before a single submission.
set -euo pipefail
umask 077
root=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
tag=hybrid-scale-e7c3f2b3
tp="$root/runtime/transfer/$tag"
wp="$root/runtime/worktrees/$tag"
out="$root/runtime/outputs/research/$tag"
deps="$root/runtime/transfer/hybrid-batch-581e58bf"
py="$root/runtime/outputs/reviews/c108-359-2y/compat-jax0101-v1/python"
for path in "$root" "$wp" "$tp" "$out" "$py" "$deps/optax028" "$deps/modules" "$deps/psutil-only" "$tp/inputs" "$tp/identity.txt" "$tp/scale_fit_cnall.sh"; do
    test "$(readlink -f "$path")" = "$path"
done
test "$(pwd -P)" = "$tp"
read -r commit package launcher script < "$tp/identity.txt"
[[ "$commit" =~ ^[0-9a-f]{40}$ && "$package" =~ ^[0-9a-f]{64}$ ]]
for pair in "$launcher  $py" "$script  $tp/scale_fit_cnall.sh" "$package  $tp/inputs/run.json"; do
    printf '%s\n' "$pair" | sha256sum -c -
done
mode=${1:---full}
if [[ "$mode" == --probe || "$mode" == --dry-run ]]; then
    [[ "$(hostname -s)" =~ ^(ib)?test0[1-4]$ ]]
    test -z "${SLURM_JOB_ID:-}"
    phase=probe
    attempt="${2:-1}"
    [[ "$attempt" =~ ^[1-9][0-9]?$ ]]
    dest="$out/probe-$attempt"
else
    test "$mode" = --full
    [[ "${SLURM_JOB_ID:-}" =~ ^[1-9][0-9]*$ ]]
    test "$SLURM_JOB_PARTITION" = cnall
    test "$SLURM_CPUS_PER_TASK" = 1
    test "$SLURM_NTASKS" = 1
    test "$SLURM_JOB_NUM_NODES" = 1
    test "${SLURM_CPUS_ON_NODE:-1}" = 1
    test "$(readlink -f "$tp/probe.checked")" = "$tp/probe.checked"
    read -r approved input verified < "$tp/probe.checked"
    test "$approved" = "$commit"
    test "$input" = "$package"
    [[ "$verified" =~ ^[0-9a-f]{64}$ ]]
    phase=full
    dest="$out/paid-$SLURM_JOB_ID"
fi
test "$(readlink -f "$dest")" = "$dest"
test ! -e "$dest"
cd "$wp"
test "$(git rev-parse HEAD)" = "$commit"
test "$(git rev-parse HEAD:jax_orchidee)" = 6219279e75803ed1d36847771e56e18689a55001
test -z "$(git status --porcelain)"
cmp research/monthly_coarse_graining/scale_fit_cnall.sh "$tp/scale_fit_cnall.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1
export PYTHONPATH="$deps/optax028:$deps/modules:$deps/psutil-only"
export JAX_ENABLE_COMPILATION_CACHE=false
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PJRT_NPROC=1
export ORCHIDEE_REPO_ROOT="$wp"
hostname
date -u
uptime
free -m | head -2
grep Cpus_allowed_list /proc/self/status
cpu=$("$py" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
[[ "$cpu" =~ ^[0-9]+$ ]]
cache="$dest-cache"
test "$(readlink -f "$cache")" = "$cache"
test ! -e "$cache"
cmd=(taskset -c "$cpu" "$py" -B -u -m research.monthly_coarse_graining.bridge_scale_remote
    --cpu "$cpu" --input "$tp/inputs" --seal "$package" --cache "$cache" --phase "$phase" --output "$dest")
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ "$mode" == --dry-run ]]; then exit 0; fi
mkdir "$cache"
export TMPDIR="$cache" XDG_CACHE_HOME="$cache"
"${cmd[@]}"
test -f "$dest/complete.json"
date -u
