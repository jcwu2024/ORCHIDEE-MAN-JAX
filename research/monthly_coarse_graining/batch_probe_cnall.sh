#!/usr/bin/env bash
#SBATCH -J hybrid-check
#SBATCH --partition=cnall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH -o probe-%j.out
#SBATCH -e probe-%j.err

# Offline, one single-worker control followed by four copies of exactly the same update.
set -euo pipefail
umask 077
root=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
tp="$root/runtime/transfer/hybrid-batch-581e58bf"
wp="$root/runtime/worktrees/hybrid-batch-581e58bf"
out="$root/runtime/outputs/research/hybrid-batch-581e58bf"
py="$root/runtime/outputs/reviews/c108-359-2y/compat-jax0101-v1/python"
for path in "$root" "$wp" "$tp" "$out" "$py" "$tp/optax028" "$tp/modules" "$tp/psutil-only" "$tp/windows" "$tp/inputs" "$tp/jax-cache"; do
    test "$(readlink -f "$path")" = "$path"
done
test "$(pwd -P)" = "$tp"
test "$(git --git-dir="$wp/.git" rev-parse HEAD)" = 7df74b0bf08b02fbcc45fabc5df5415e0a618380
cd "$wp"
test -z "$(git status --porcelain)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1 TMPDIR="$tp"
export PYTHONPATH="$tp/optax028:$tp/modules:$tp/psutil-only"
export JAX_COMPILATION_CACHE_DIR="$tp/jax-cache"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PJRT_NPROC=1
hostname
uptime
free -g | head -2
grep Cpus_allowed_list /proc/self/status
if [[ ${1:-} = --dry-run ]]; then
    dest="$out/paid-dry-run"
else
    test "$#" -eq 0
    [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]
    test "$SLURM_CPUS_PER_TASK" = 4
    test "$SLURM_JOB_PARTITION" = cnall
    dest="$out/paid-$SLURM_JOB_ID"
    test "$(readlink -m "$dest")" = "$dest"
    mkdir "$dest"
    test "$(readlink -f "$dest")" = "$dest"
fi
# On SMT hosts the allocation can expose more than four logical CPU ids.
read -r -a cpus < <("$py" -B - <<'PY'
import os
from pathlib import Path
cores = {}
for cpu in sorted(os.sched_getaffinity(0)):
    topology = Path("/sys/devices/system/cpu") / f"cpu{cpu}" / "topology"
    key = tuple((topology / n).read_text().strip() for n in ("physical_package_id", "core_id"))
    cores.setdefault(key, cpu)
assert len(cores) >= 4, cores
print(*list(cores.values())[:4])
PY
)
test "${#cpus[@]}" -eq 4
run_probe(){
    local label=$1 cpu=$2
    shift 2
    local cmd=(taskset -c "$cpu" "$py" -B -u -m research.monthly_coarse_graining.batch_probe run --cpu "$cpu"
               --inputs "$tp/inputs" --reference "$tp/windows" --output "$dest/$label" "$@")
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ "$dest" != "$out/paid-dry-run" ]]; then
        "${cmd[@]}" > "$dest/$label.log" 2>&1
        test -f "$dest/$label/complete.json"
    fi
}
run_probe single "${cpus[0]}" --invalid
pids=()
for cpu in "${cpus[@]}";do
    run_probe "core-$cpu" "$cpu" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
exit "$status"
