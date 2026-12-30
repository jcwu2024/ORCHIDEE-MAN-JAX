#!/usr/bin/env bash
#SBATCH --partition=cnall
#SBATCH --job-name=cmpD16-v1
#SBATCH --nodes=3
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=produce-%j.out
#SBATCH --error=produce-%j.err
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=compact-d16-formal-20261230
tr=$rt/transfer/$tag
out=$rt/outputs/research/$tag
vault=$rt/outputs/research/compact-d16-vault-20261230
repo=$rt/deployment/repository.git
base=$rt/worktrees/compact-unified-54eef0c6-df0319fd1d2b
deps=$rt/transfer/hybrid-batch-581e58bf
kit=$rt/transfer/compact-669-9c68b146f250
py=$rt/outputs/reviews/c108-359-2y/compat-jax0101-v1/python
tool=research/compact_physics/d16_formal
mode=${1:-allocation}
if [[ $mode == sample ]];then
    [[ $# == 4 && -z ${SLURM_JOB_ID:-} && $(hostname -s) =~ ^ibtest0[1-4]$ && $4 =~ ^[0-9]+$ && $3 =~ ^sample-[0-9]{2}$ ]]
    rev=$2 label=$3 cpu=$4 rank=0 route=public
else
    rev=$D16_CODE label=$D16_LABEL
    [[ $label == batch-02 && $D16_PERMIT =~ ^[0-9a-f]{64}$ ]]
fi
[[ $rev =~ ^[0-9a-f]{40}$ && $(pwd -P) == "$tr" ]]
bin=$tr/${rev:0:12}/$tool
for f in "$tr" "$bin" "$out" "$vault" "$repo" "$py" "$kit" "$kit/raw-01" "$base" "$deps"/{optax028,modules,psutil-only} "$tr/master.json" "$rt/data";do
    [[ -e $f && $(readlink -f "$f") == "$f" ]]
done
[[ $(sha256sum "$0"|cut -d' ' -f1) == "$(sha256sum "$bin/produce.sh"|cut -d' ' -f1)" ]]
for f in __init__.py archive.py dispatch.py plan.py producer.py recovery.py produce.sh;do
    [[ $(git --git-dir="$repo" rev-parse "$rev:$tool/$f") == "$(git hash-object "$bin/$f")" ]]
done
printf '%s  %s\n' 8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524 "$py" \
    7b7e3ad1e586d08baf504026badd7ab8a363e688c649774922c8051964b124ff "$tr/master.json" \
    9c68b146f25098467cf26ef66726a2aa912821688b23a645061be6605ef4b4b4 "$kit/population.json" \
    c495936bb2a7f13311e424a4b0311fdb7e258f1e6a18690985dc8a05950226c4 "$kit/decks.zip" \
    db6a767ffec72f08039c933132ad35811fac2950bb5f419b9478cd256496f60b "$kit/raw-01/receipt.json" | sha256sum -c --quiet -
(
    cd "$base"
    [[ $(git rev-parse HEAD) == df0319fd1d2b5c2aee024cb2524e61e17925d4d5 ]]
    [[ $(git rev-parse HEAD:jax_orchidee) == 6219279e75803ed1d36847771e56e18689a55001 ]]
    [[ $(git rev-parse HEAD:research/compact_physics) == dbba1e469003ce0d08787ce693238e7cfa7aef0b ]]
    [[ $(git rev-parse HEAD:research/monthly_coarse_graining) == ccbc734ca4a3db133e661319df600a8e60f1081a ]]
    [[ -z $(git status --porcelain --untracked-files=all) ]]
)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export ORCHIDEE_REPO_ROOT="$base" ORCHIDEE_HYBRID_CAMPAIGN=expand_837c9fb5
export ORCHIDEE_DATA_ROOT="$rt/data" ORCHIDEE_REFERENCE_ROOT="$rt/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false ORCHJAX_DISABLE_COMPILATION_CACHE=1
export PYTHONPATH="$bin/..:$base:$deps/optax028:$deps/modules:$deps/psutil-only"
export GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=2"
unset XLA_FLAGS PJRT_NPROC JAX_DISABLE_JIT JAX_DEFAULT_MATMUL_PRECISION ORCHJAX_RETAIN_LOADED_LATER_BLOCK
make_group() {
    local root=$1
    [[ ! -e "$root" && ! -L "$root" && $(readlink -f "$root") == "$root" ]]
    mkdir "$root"
    mkdir "$root"/{claims,shards,seals,logs}
}
if [[ $mode == sample ]];then
    make_group "$out/$label"
else
    permit=$tr/permits/$label.json
    [[ $(readlink -f "$permit") == "$permit" ]]
    printf '%s  %s\n' "$D16_PERMIT" "$permit" | sha256sum -c --quiet -
    read -r ranks seconds per used sample proof < <(python3 -B -c '
import json,sys
d=json.load(open(sys.argv[1]))
assert d["code"]==sys.argv[2] and d["label"]==sys.argv[3]
print(d["ranks"], d["seconds"], d["per_node"], d["used"], d["sample"]["label"],d["sample"]["digest"])' "$permit" "$rev" "$label")
    [[ $ranks =~ ^[0-9]+$ && $seconds =~ ^[0-9]+$ && $per =~ ^[1-4]$ && $used =~ ^[0-9]+$ && $sample =~ ^sample-[0-9]{2}$ && $proof =~ ^[a-f0-9]{64}$ ]]
    ((ranks>0 && ranks<=24 && ranks%per==0 && ranks/per<=6 && seconds>0 && seconds<=43200 && used+seconds*ranks<=1036800))
    nodes=$((ranks/per))
    completed=$out/$sample/read-0.json
    [[ $(readlink -f "$completed") == "$completed" ]]
    printf '%s  %s\n' "$proof" "$completed" |sha256sum -c --quiet -
    for term in "\"code\":\"$rev\"" '"ok":true' '"kind":"sample"' '"keys":["005.0-069.0","305.0-097.0"]';do grep -Fq "$term" "$completed";done
    if [[ $mode == check ]];then
        [[ -z ${SLURM_JOB_ID:-} && ! -e $out/$label && ! -e $vault/$label && ! -e .$label-submit ]]
        [[ $ranks == 12 && $seconds == 10800 && $per == 4 && $used != 0 ]]
        first=$(sacct -X -j 17822307 -n -P -o JobID,State,AllocCPUS,ElapsedRaw)
        IFS='|' read -r jid status cpus elapsed _ <<<"$first"
        [[ $jid == 17822307 && $status =~ ^(COMPLETED|FAILED)$ && $cpus == 24 && $elapsed =~ ^[0-9]+$ ]]
        (( used == cpus*elapsed ))
        [[ -f "$tr/permits/batch-01-counts.json" && -f "$out/batch-01/index.sha256" ]]
        jobs=$(squeue -h -u liwei -o '%j %Z %o')
        if grep -Fq -e "$tr" -e cmpD16-v1 <<<"$jobs";then exit 87;fi
        echo "check $nodes $ranks $seconds $per $used $proof"
        exit 0
    fi
    [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_TASK_ID:-} && $SLURM_JOB_PARTITION == cnall ]]
    [[ $SLURM_JOB_NUM_NODES == "$nodes" && $SLURM_NTASKS == "$ranks" && $SLURM_CPUS_PER_TASK == 1 ]]
    if [[ $mode == allocation ]];then
        [[ $# == 0 ]]
        make_group "$out/$label"
        make_group "$vault/$label"
        scontrol show job "$SLURM_JOB_ID" -o > "$out/$label/launch"
        limit=$(printf '%02d:%02d:%02d' $((seconds/3600)) $((seconds/60%60)) $((seconds%60)))
        grep -Fq "TimeLimit=$limit " "$out/$label/launch"
        export D16_SECONDS=$seconds D16_END=$(($(date +%s)+seconds-210))
        if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]] && (( SLURM_JOB_END_TIME-210 < D16_END ));then
            export D16_END=$((SLURM_JOB_END_TIME-210))
        fi
        rc=0
        for route in public sealed;do
            root=$out/$label
            if [[ $route == sealed ]];then root=$vault/$label; fi
            if (( $(date +%s)+600 >= D16_END ));then rc=2; break;fi
            date -Is;echo "begin $route"
            srun --nodes="$nodes" --ntasks="$ranks" --ntasks-per-node="$per" --cpus-per-task=1 --exact --cpu-bind=cores \
                --kill-on-bad-exit=0 --wait="$seconds" --output="$root/logs/step-%t.log" --error="$root/logs/step-%t.err" \
                bash "$bin/produce.sh" worker "$route" || rc=3
            date -Is;echo "end $route"
            export COMPACT_ROUTE="$route" TMPDIR="$root" ORCHIDEE_OUTPUT_ROOT="$root" XDG_CACHE_HOME="$root"
            ( cd "$base"; taskset -c "$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)" "$py" -B -m d16_formal.dispatch gather "$rev" "$label" "$route" ) >"$root/logs/gather.log" 2>&1 || rc=4
        done
        exit "$rc"
    fi
    [[ $mode == worker && $# == 2 && $2 =~ ^(public|sealed)$ && $SLURM_PROCID =~ ^[0-9]+$ && $D16_END =~ ^[0-9]+$ ]]
    route=$2 rank=$SLURM_PROCID
    cpu=$(awk '/Cpus_allowed_list/{split($2,v,/[-,]/);print v[1]}' /proc/self/status)
fi
home=$out/$label
if [[ $route == sealed ]];then home=$vault/$label; fi
[[ $(readlink -f "$home") == "$home" ]]
export COMPACT_ROUTE=$route ORCHIDEE_OUTPUT_ROOT=$home TMPDIR=$home XDG_CACHE_HOME=$home
cd "$base"
log=$home/logs/worker-$rank.log
set -C
: > "$log"
date -Is; hostname; uptime; free -m; grep Cpus_allowed_list /proc/self/status
if [[ $mode == worker ]];then
    awk -v n="$per" '/MemAvailable/{ok=($2>=(n*10+4)*1048576)}END{exit !ok}' /proc/meminfo
fi
for action in run read;do
    if ! taskset -c "$cpu" nice -n 5 "$py" -B -u -m d16_formal.dispatch "$action" "$rev" "$label" "$route" >>"$log" 2>&1;then
        tail -24 "$log"|cut -c1-260
        exit 1
    fi
done
if [[ $mode == sample ]];then
    taskset -c "$cpu" "$py" -B -u -m d16_formal.dispatch gather "$rev" "$label" "$route" >>"$log" 2>&1 || { tail -20 "$log"; exit 1; }
fi
tail -3 "$log"|cut -c1-200
date -Is
