#!/usr/bin/env bash
#SBATCH -J cwsun
#SBATCH -p cnall
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --time=00:55:00
#SBATCH --no-requeue
#SBATCH --output=sun-%j.out
#SBATCH --error=sun-%j.err
# One allocation at a time. "probe" needs --ntasks=1 and is for occupied test nodes.
# Only a separate manual invocation can start the four trajectories after readback.
set -euo pipefail
umask 077
[[ $# == 5 ]]
mode=$1 rev=$2 stage=$3 sample=$4 pin=$5
[[ $rev =~ ^[a-f0-9]{40}$ && $sample =~ ^sun-check-[0-9][0-9]$ && $pin =~ ^[a-f0-9]{64}$ ]]
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-thaw-99dea913
out=$rt/outputs/research/$tag
cross=$rt/outputs/research/compact-winter-99dea913/column-cross
wp=$rt/worktrees/$tag
bin=$wp/research/compact_physics/winter
tool=$bin/sensitivity.sh
sun=$rt/transfer/$tag/shortwave-01.npz
[[ $(pwd -P) == "$out" && $(readlink -f "$wp") == "$wp" && $(readlink -f "$bin") == "$bin" ]]
[[ $(readlink -f "$cross") == "$cross" && $(readlink -f "$sun") == "$sun" ]]
(
  cd "$wp"
  [[ $(git rev-parse HEAD) == "$rev" && -z $(git status --porcelain --untracked-files=all) ]]
)
bash -n "$bin/run.sh"
printf '%s  %s\n' 8dd2a63785a9e8c98dded38232a43d703da78af1bbc8a8a11812e51eb39f34cb "$sun" \
  "$(sha256sum "$tool" | cut -d' ' -f1)" "$0" | sha256sum -c --quiet -
inspect() {
    local folder=$1 digest=$2 arm=$3 commit=$4
    [[ $(readlink -f "$folder") == "$folder" && $(cat "$folder/receipt") == "$digest" ]]
    printf '%s  %s\n' "$digest" "$folder/run.json" | sha256sum -c --quiet -
    grep -Fq "\"code\": \"$commit\"" "$folder/run.json"
    grep -Fq "\"arm\": \"$arm\"" "$folder/run.json"
    grep -Fq '"ctrl_exact": true' "$folder/run.json"
    grep -Fq '"finished": true' "$folder/run.json"
    grep -Fq '"release": false' "$folder/run.json"
}
inspect "$cross" 584802a71f0c6e9c3125468185cb881a30618284a6c242e35c22541e59281a17 cross e6a3cd2c3a18158cfd6b92e546327f14839e2a58
inspect "$out/repeat-02" 6ff388ce0ff63de2c19590a73d78586545880025cacddeaa6ca3a3ef3687bc93 repeat b02413aaaf7665dad47ce88e46c9b07828116a68
if [[ $stage == probe ]]; then
    n=1
    [[ $sample == sun-check-01 && $pin == "$(cat repeat-02/receipt)" ]]
    arms=(sun-check grain matched sun-warm)
    labels=("$sample" grain-02 matched-02 sun-warm-01)
else
    [[ $stage == response ]]
    n=2
    inspect "$out/$sample" "$pin" sun-check "$rev"
    grep -Fq '"january_exact": true' "$sample/run.json"
    grep -Fq '"last_clock": 36384' "$sample/run.json"
    arms=(sun-natural sun-plus tail-repeat sun-cross)
    labels=(response-sun-natural response-sun-plus response-tail-repeat response-sun-cross)
fi
check_empty() {
    local d
    for d in "${labels[@]}"; do
        [[ ! -e $d && ! -L $d && ! -e $d.log && ! -L $d.log && ! -e $d-measure.log ]]
    done
}
if [[ $mode == check ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ! -e $stage-claim ]]
    dirs=$(squeue -h -u "$USER" -o "%Z")
    if grep -Fqx -e "$out" -e "$(dirname "$cross")" <<<"$dirs"; then exit 96; fi
    check_empty
    sha256sum "$tool" "$bin/run.sh" "$sun" "$cross/run.json" repeat-02/run.json
    printf '%s\n' "Checked: $stage, $n cores, ${labels[*]}"
    exit 0
fi
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && $SLURM_JOB_PARTITION == cnall && -z ${SLURM_ARRAY_TASK_ID:-} ]]
[[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == "$n" && $SLURM_CPUS_PER_TASK == 1 ]]
if [[ $mode == run ]]; then
    date -Is; hostname; uptime; free -m
    awk -v n="$n" '/MemAvailable/{exit ($2 < 12582912*n)}' /proc/meminfo
    check_empty
    mkdir "$stage-claim"
    exec srun --nodes=1 --ntasks="$n" --cpus-per-task=1 --exact --cpu-bind=cores --kill-on-bad-exit=0 --wait=3300 \
        bash "$tool" worker "$rev" "$stage" "$sample" "$pin"
fi
[[ $mode == worker && $SLURM_PROCID =~ ^[01]$ && $SLURM_PROCID -lt $n ]]
cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
set -C
rc=0
for ((i=SLURM_PROCID; i<${#arms[@]}; i+=n)); do
    arm=${arms[$i]}
    dir=${labels[$i]}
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
