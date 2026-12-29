#!/usr/bin/env bash
#SBATCH -J cwfollow
#SBATCH -p cnall
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=1
#SBATCH --time=01:15:00
#SBATCH --no-requeue
#SBATCH --output=follow-%j.out
#SBATCH --error=follow-%j.err
# One offline allocation. The controller never submits, cancels or retries.
set -euo pipefail
umask 077
[[ $# == 6 ]]
mode=$1 rev=$2 probe=$3 pin=$4 pilot=$5 pilot_pin=$6
[[ $rev =~ ^[a-f0-9]{40}$ && $probe =~ ^repeat-[0-9][0-9]$ && $pin =~ ^[a-f0-9]{64}$ ]]
[[ $pilot =~ ^resume-[0-9][0-9]$ && $pilot_pin =~ ^[a-f0-9]{64}$ ]]
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-thaw-99dea913
out=$rt/outputs/research/$tag
parents=$rt/outputs/research/compact-winter-99dea913
wp=$rt/worktrees/$tag
bin=$wp/research/compact_physics/winter
tool=$bin/follow.sh
[[ $(pwd -P) == "$out" && $(readlink -f "$wp") == "$wp" && $(readlink -f "$bin") == "$bin" ]]
[[ $(readlink -f "$parents") == "$parents" ]]
(
  cd "$wp"
  [[ $(git rev-parse HEAD) == "$rev" && -z $(git status --porcelain --untracked-files=all) ]]
)
printf '%s  %s\n' "$pin" "$probe/run.json" "$pilot_pin" "$pilot/run.json" \
  "$(sha256sum "$tool" | cut -d' ' -f1)" "$0" | sha256sum -c --quiet -
[[ $(cat "$probe/receipt") == "$pin" && $(cat "$pilot/receipt") == "$pilot_pin" ]]
grep -Fq "\"code\": \"$rev\"" "$probe/run.json"
grep -Fq "\"code\": \"$rev\"" "$pilot/run.json"
grep -Fq '"arm": "repeat"' "$probe/run.json"
grep -Fq '"arm": "resume"' "$pilot/run.json"
grep -Fq '"january_exact": true' "$pilot/run.json"
for d in "$pilot" "$probe"; do
    [[ $(readlink -f "$d") == "$out/$d" ]]
    grep -Fq '"ctrl_exact": true' "$d/run.json"
    grep -Fq '"finished": true' "$d/run.json"
done
# Metadata and receipt check only. Numeric hashes are rechecked by each arm.
python3 -B - "$bin/PARENTS.json" "$parents" <<'PY'
import hashlib, json, sys
from pathlib import Path
def expect(ok):
    if not ok:
        sys.exit("prefix preflight failed")
pins = json.loads(Path(sys.argv[1]).read_bytes())
expect(set(pins) == {"natural", "cross", "plus"})
for key, pin in pins.items():
    folder = Path(sys.argv[2]) / ("column-" + key)
    expect(folder.resolve() == folder)
    raw = (folder / "run.json").read_bytes()
    expect(hashlib.sha256(raw).hexdigest() == pin == (folder / "receipt").read_text().strip())
    record = json.loads(raw)
    expect(record["arm"] == key and record["finished"] and record["ctrl_exact"] and not record["release"])
    expect(record["code"] == "e6a3cd2c3a18158cfd6b92e546327f14839e2a58")
    expect(all((folder / (k + ".npz")).is_file() for k in record["files"]))
PY
full=(full-neighbor full-repeat)
compact=(tail-natural tail-cross tail-plus)
bash -n "$bin/run.sh"
if [[ $mode == check ]]; then
    [[ -z ${SLURM_JOB_ID:-} ]]
    [[ ! -e follow-claim ]]
    dirs=$(squeue -h -u "$USER" -o "%Z")
    if grep -Fqx -e "$out" -e "$parents" <<<"$dirs"; then exit 96; fi
    for arm in "${full[@]}" "${compact[@]}"; do
        [[ ! -e "follow-$arm" && ! -e "follow-$arm.log" ]]
    done
    sha256sum "$tool" "$bin/run.sh" "$probe/run.json" "$pilot/run.json"
    exit 0
fi
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
[[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 3 && $SLURM_CPUS_PER_TASK == 1 ]]
if [[ $mode == run ]]; then
    date -Is; hostname; uptime; free -m
    awk '/MemAvailable/{exit ($2 < 37748736)}' /proc/meminfo
    mkdir follow-claim
    exec srun --nodes=1 --ntasks=3 --cpus-per-task=1 --exact --cpu-bind=cores --kill-on-bad-exit=0 --wait=4500 \
        bash "$tool" worker "$rev" "$probe" "$pin" "$pilot" "$pilot_pin"
fi
[[ $mode == worker && $SLURM_PROCID =~ ^[012]$ ]]
cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
if [[ $SLURM_PROCID != 2 ]]; then
    arms=("${full[$SLURM_PROCID]}")
else
    arms=("${compact[@]}")
fi
rc=0
for arm in "${arms[@]}"; do
    dir=follow-$arm
    printf 'starting %s %s %s %s\n' "$SLURM_JOB_ID" "$SLURM_PROCID" "$arm" "$(date -Is)"
    if [[ -e $dir || -e $dir.log ]]; then
        echo "refused duplicate $dir"
        rc=1
        continue
    fi
    if bash "$bin/run.sh" "$rev" "$cpu" "$arm" "$dir" measure > "$dir.log" 2>&1 &&
       bash "$bin/run.sh" "$rev" "$cpu" "$arm" "$dir" read >> "$dir.log" 2>&1; then
        echo "read back $arm $(cat "$dir/receipt")"
    else
        rc=1
        tail -30 "$dir.log" >&2
    fi
done
date -Is
exit "$rc"
