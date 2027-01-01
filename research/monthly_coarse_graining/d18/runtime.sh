#!/usr/bin/env bash
# D17 r15 supplies only the pinned executable stack. All writes below use D18.
set -euo pipefail
umask 077
here=$(pwd -P)
project=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
r15=$project/runtime/transfer/hybrid-d17-20261231/r15
d18=research/monthly_coarse_graining/d18
[[ "$here" =~ ^/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/transfer/hybrid-d18-20270101/r[0-9]{2}$ ]]
cd "$r15"
source research/monthly_coarse_graining/d17/runtime.sh
[[ "$sha" == 1040c792eb8f851d305c8f95f0d8f77f087920c3 ]]
cd "$here"
rev18=${here##*/}
test "$(git --git-dir="$rt/deployment/repository.git" rev-parse "refs/experiments/hybrid-d18-20270101/$rev18")" = "$(cat commit.txt)"
export D18_REF="$(cat commit.txt)"
sha256sum --quiet -c checks.sha256
out=$rt/outputs/research/hybrid-d18-20270101
[[ $(realpath "$out") == "$out" && -w "$out" ]]
d18_run(){
    local backend=$1 slot=$2 mode=$3 label=$4
    [[ "$label" =~ ^[a-z0-9-]{1,54}$ && ! -e "$out/$label" && ! -L "$out/$label" ]]
    d17_host
    local -a run=()
    if [[ -z "${SLURM_JOB_ID:-}" ]];then
        [[ "$slot" =~ ^[0-9]{1,2}$ && "$mode" =~ ^(pair|candidate|candidate-roll|replay-small)$ ]]
        if [[ "$backend" == cpu ]];then
            [[ "$(hostname -s)" =~ ^ibtest0[1-4]$ ]]
        else
            [[ "$backend" == cuda && "$(hostname -s)" =~ ^(ibc13b02n04|gln01)$ ]]
            d17_idle
        fi
        run=(timeout -k 15s 480s taskset -c "$slot,$((slot+1))")
    else
        d17_allocated
        [[ "$backend" == cuda && "$mode" =~ ^(best|later|replay|trace|repair|pilot)$ ]]
        d17_devices
    fi
    d17_env "$backend"
    py=( "${py[@]:0:2}" D18_REF="$D18_REF" "${py[@]:2}" )
    py[${#py[@]}-1]="$here/$d18/entry.py"
    exec "${run[@]}" "${py[@]}" "$mode" "$out/$label"
}
