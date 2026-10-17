#!/bin/bash
# Terminal accounting + compact protocol/reports. No model array read or hashes.
set -euo pipefail
PROJECT=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
EXEC_ROOT=$PROJECT/runtime/outputs/research/global_throughput/cpu48-startup-fixed-execution-20261018
CODE=$PROJECT/runtime/worktrees/global-throughput-cpu48-startup-fix-20261017
PREP=$PROJECT/runtime/outputs/research/global_throughput/cpu48-startup-fix-20261017
JOB=15941055
RUN=$PROJECT/runtime/outputs/research/global_throughput/server-benchmark/cpu48-independent-$JOB
COLLECT=$EXEC_ROOT/terminal-$JOB
state=$(/rmprog/slurm/v22.05.7/bin/sacct -X -n -j "$JOB" -P -o JobIDRaw,State | awk -F'|' -v id="$JOB" '$1==id{print $2}')
case "$state" in COMPLETED|FAILED|TIMEOUT|CANCELLED*|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE|REVOKED) ;; *) echo "not terminal: $state" >&2; exit 2;; esac
if [[ -d $COLLECT ]]; then
  # Only our known partial metadata collection may be resumed. No job action.
  test -f "$COLLECT/collected-utc.txt"
  test ! -e "$COLLECT/sacct-parent.psv"
  cp "$COLLECT/collected-utc.txt" "$COLLECT/initial-incomplete-collection-utc.txt"
else
  mkdir "$COLLECT"
fi
date -u +%FT%TZ > "$COLLECT/collected-utc.txt"
set +e
/rmprog/slurm/v22.05.7/bin/scontrol show job -o "$JOB" > "$COLLECT/scontrol-one-line.txt" 2> "$COLLECT/scontrol-one-line.stderr"
printf '%s\n' "$?" > "$COLLECT/scontrol-one-line.exit.txt"
/rmprog/slurm/v22.05.7/bin/scontrol show job --details "$JOB" > "$COLLECT/scontrol-details.txt" 2> "$COLLECT/scontrol-details.stderr"
printf '%s\n' "$?" > "$COLLECT/scontrol-details.exit.txt"
set -e
/rmprog/slurm/v22.05.7/bin/sacct -X -j "$JOB" -P -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocCPUS,NNodes,NodeList,AllocTRES,CPUTimeRAW,TotalCPU,UserCPU,SystemCPU,Submit,Start,End,TimelimitRaw > "$COLLECT/sacct-parent.psv"
/rmprog/slurm/v22.05.7/bin/sacct -j "$JOB" -P -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocCPUS,NNodes,NodeList,AllocTRES,CPUTimeRAW,TotalCPU,UserCPU,SystemCPU,MaxRSS > "$COLLECT/sacct-all-rows.psv"
cp "$PROJECT/runtime/logs/global_cpu48_independent_$JOB.txt" "$COLLECT/stdout.txt"
cp "$EXEC_ROOT/submission-once.lock/initial-scontrol.txt" "$COLLECT/initial-scontrol.txt"
cp "$EXEC_ROOT/submission-once.lock/"{sbatch.stdout,sbatch.stderr,sbatch-exit.txt,job-id.txt,request-start-utc.txt,request-start-local.txt,receipt-utc.txt,approved-resources.txt,execution-commit.txt,PATH.txt} "$COLLECT/"
if [[ -d $RUN ]]; then
  find "$RUN" -maxdepth 4 -type f -not -path '*/scalar-worker-cache/*' -printf '%P|%s|%T@\n' | sort > "$COLLECT/run-file-metadata.psv"
  (cd "$RUN" && find . -maxdepth 4 -type f -not -path './scalar-worker-cache/*' \( -name '*.json' -o -name '*.jsonl' -o -name '*.txt' -o -name '*.claim' \) -print | sort) > "$COLLECT/protocol-file-list.txt"
  tar -czf "$COLLECT/protocol-metadata.tar.gz" -C "$RUN" -T "$COLLECT/protocol-file-list.txt"
fi
{
  printf 'execution_HEAD='; (cd "$CODE" && /usr/bin/git rev-parse HEAD)
  printf 'execution_status_begin\n'; (cd "$CODE" && /usr/bin/git status --porcelain --untracked-files=all)
  printf 'execution_status_end\n'
  printf 'approved_proposal_sha256='; sha256sum "$PREP/PROPOSED_CPU48_STARTUP_FIXED.sh"
  printf 'admission_sha256='; sha256sum "$PREP/scalar-admission.json"
  printf 'alternate_dependencies='; if [[ -e "$CODE/.git/objects/info/alternates" ]]; then cat "$CODE/.git/objects/info/alternates"; else echo none; fi
} > "$COLLECT/execution-and-protocol-state.txt"
tar -czf "$EXEC_ROOT/terminal-$JOB.tar.gz" -C "$EXEC_ROOT" "terminal-$JOB"
printf 'collected_dir=%s\n' "$COLLECT"
cat "$COLLECT/sacct-parent.psv"
cat "$COLLECT/execution-and-protocol-state.txt"
