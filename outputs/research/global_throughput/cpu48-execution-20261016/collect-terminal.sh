#!/bin/bash
# Only terminal accounting and compact metadata. Never read/move model arrays.
set -euo pipefail
PROJECT=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
EXEC_ROOT=$PROJECT/runtime/outputs/research/global_throughput/cpu48-execution-20261016
CODE=$PROJECT/runtime/worktrees/global-throughput-cpu48-independent-20261016
PREP=$PROJECT/runtime/outputs/research/global_throughput/cpu48-preparation-20261016
JOB=15916204
RUN=$PROJECT/runtime/outputs/research/global_throughput/server-benchmark/cpu48-independent-$JOB
COLLECT=$EXEC_ROOT/terminal-$JOB
mkdir "$COLLECT"
date -u +%FT%TZ > "$COLLECT/collected-utc.txt"
/rmprog/slurm/v22.05.7/bin/scontrol show job -o "$JOB" > "$COLLECT/scontrol-one-line.txt"
/rmprog/slurm/v22.05.7/bin/scontrol show job --details "$JOB" > "$COLLECT/scontrol-details.txt"
/rmprog/slurm/v22.05.7/bin/sacct -X -j "$JOB" -P -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocCPUS,NNodes,NodeList,AllocTRES,CPUTimeRAW,TotalCPU,UserCPU,SystemCPU,Submit,Start,End,TimelimitRaw > "$COLLECT/sacct-parent.psv"
/rmprog/slurm/v22.05.7/bin/sacct -j "$JOB" -P -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocCPUS,NNodes,NodeList,AllocTRES,CPUTimeRAW,TotalCPU,UserCPU,SystemCPU,MaxRSS > "$COLLECT/sacct-all-rows.psv"
cp "$PROJECT/runtime/logs/global_cpu48_independent_$JOB.txt" "$COLLECT/stdout.txt"
cp "$EXEC_ROOT/submission-once.lock/initial-scontrol.txt" "$COLLECT/initial-scontrol.txt"
cp "$EXEC_ROOT/submission-once.lock/"{sbatch.stdout,sbatch.stderr,sbatch-exit.txt,job-id.txt,request-start-utc.txt,request-start-local.txt,receipt-utc.txt,approved-resources.txt,execution-commit.txt,PATH.txt} "$COLLECT/"
{
  if [[ -e $RUN ]]; then
    printf 'RUN_ROOT_exists=true\n'
    find "$RUN" -maxdepth 2 -type f -printf '%P\n' | sort
  else printf 'RUN_ROOT_exists=false\nrank_count=0\nworker_count=0\nprotocol_receipts=not_created\n'; fi
  printf 'execution_HEAD='; (cd "$CODE" && /usr/bin/git rev-parse HEAD)
  printf 'execution_status_begin\n'; (cd "$CODE" && /usr/bin/git status --porcelain --untracked-files=all)
  printf 'execution_status_end\n'
  printf 'approved_proposal_sha256='; sha256sum "$PREP/PROPOSED_CPU48_INDEPENDENT.sh"
  printf 'admission_sha256='; sha256sum "$PREP/scalar-admission.json"
  printf 'runtime_git_adapter_sha256='; sha256sum "$EXEC_ROOT/compat-bin/git"
} > "$COLLECT/execution-and-protocol-state.txt"
sed -n '49,89p' "$CODE/scripts/hpc/slurm_global_cpu48_independent.sh" > "$COLLECT/pinned-startup-parser.txt"
printf 'collected_dir=%s\n' "$COLLECT"
cat "$COLLECT/sacct-parent.psv"
cat "$COLLECT/execution-and-protocol-state.txt"
