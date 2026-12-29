#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=cronsite
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=02:20:00
#SBATCH --no-requeue
#SBATCH --output=onsite-%j.out
#SBATCH --error=onsite-%j.err
set -euo pipefail
[[ $# == 3 || $# == 4 ]]
mode=$1 bundle=$2 proof=$3
rev=bd1f84f5380591daf47703168c04f5eeff86bf42
source /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-renew-7ad17f81-window/research/compact_physics/renewal/launch.sh
label=onsite-01
src=$rt/transfer/$tag/$label
bindir=$out/onsite-input-01
[[ $bundle =~ ^[a-f0-9]{64}$ && $(readlink -f "$src") == "$src" && $wp == "$rt/worktrees/$tag-window" ]]
(cd "$src";echo "$bundle  checksums" |sha256sum -c --quiet -;sha256sum -c --quiet checksums)
cmp -s "$src/onsite.sh" "$0"
[[ $(cat submitted-probes-01/receipt) == "Submitted batch job 17784817" ]]
[[ $(cat submitted-window-01/receipt) == "Submitted batch job 17788649" ]]
echo 'a5f673532c434a5370b30a2778a761a53f60c939e8830c55031391c11b99b9d3  proof-window-01.json'|sha256sum -c --quiet -
echo '0bb00a91d5ed6b073bfb42e79783e2c229a86042238fbae22e1c677cba6169af  window-01/snow319/run.json'|sha256sum -c --quiet -
if [[ $mode != worker ]]; then [[ ! -e $label && ! -L $label ]];fi
if [[ $mode == verify ]];then
    [[ $# == 4 && $4 =~ ^[0-9]+$ && $proof == free && -z ${SLURM_JOB_ID:-} && $(hostname -s) =~ ^ibtest0[1-4]$ ]]
    [[ ! -e "$bindir" && ! -L "$bindir" ]]
    cpu=$4
    rank=0
    need=1
else
    [[ $# == 3 && $proof =~ ^[a-f0-9]{64}$ && $(readlink -f "$bindir") == "$bindir" && $(cat "$bindir/receipt") == "$proof" ]]
    echo "$proof  $bindir/proof.json" |sha256sum -c --quiet -
    if [[ $mode == check ]]; then
        [[ -z ${SLURM_JOB_ID:-} && ! -e submitted-$label && ! -L submitted-$label ]]
        active=$(squeue -h -u liwei -o '%Z %o')
        if grep -F "$out" <<<"$active" |grep -F "$label";then exit 86;fi
        date -Is;sha256sum "$bin"/{confirm,windows}.py "$src/onsite.py";exit 0
    fi
    [[ $SLURM_JOB_PARTITION == cnall && $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 2 && $SLURM_CPUS_PER_TASK == 1 ]]
    [[ $SLURM_JOB_ID =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} ]]
    if [[ $mode == run ]];then
        mkdir "$label"
        scontrol show job "$SLURM_JOB_ID" -o > "$label/launch"
        grep -qF 'TimeLimit=02:20:00 ' "$label/launch"
        exec srun --nodes=1 --ntasks=2 --ntasks-per-node=2 --cpus-per-task=1 --exact --cpu-bind=cores \
            --kill-on-bad-exit=0 --wait=8400 bash "$src/onsite.sh" worker "$bundle" "$proof"
    fi
    [[ $mode == worker && $SLURM_PROCID =~ ^[01]$ && $(readlink -f "$label") == "$out/$label" ]]
    rank=$SLURM_PROCID
    need=2
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
fi
date -Is;hostname;uptime;free -m;grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
awk -v n="$need" '/MemAvailable/{ok=($2>=(4+n*13)*1048576)}END{exit !ok}' /proc/meminfo
[[ $(awk '/Mems_allowed_list/{print $2}' /proc/self/status) == 0-1 ]]
headroom() {
    awk '$3=="MemFree:"{f=$4} $3=="FilePages:"{p=$4} $3=="Shmem:"{s=$4} END{printf "%.0f\n",f+p-s}' "/sys/devices/system/node/node$1/meminfo"
}
a=$(headroom 0);b=$(headroom 1)
[[ $a =~ ^[0-9]+$ && $b =~ ^[0-9]+$ ]]
preferred=$rank
if (( a<13631488 || b<13631488 || need==1 ));then
    preferred=0; if (( b>a ));then preferred=1;fi
fi
echo "rank $rank cpu $cpu free+file-shmem KiB $a $b preferred $preferred"
bind=(taskset -c "$cpu" numactl --preferred="$preferred")
"${bind[@]}" numactl --show
cd "$wp"
control() { "${bind[@]}" "$py" -B -u "$src/onsite.py" "$1" "$bundle" "$proof"; }
if [[ $mode == verify ]];then control verify;date -Is;exit 0;fi
keys=(warm natural); key=${keys[$rank]}
log=$out/$label/$key.log
set -C
if control run > "$log" 2>&1 && control read >> "$log" 2>&1;then
    tail -3 "$log"
else
    tail -16 "$log" >&2
    exit 1
fi
date -Is
