#!/bin/bash
# Exactly one approved proposal invocation. Permanent mkdir lock is never removed.
set -euo pipefail
PROJECT=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
EXEC_ROOT=$PROJECT/runtime/outputs/research/global_throughput/cpu48-execution-20261016
PROPOSAL=$PROJECT/runtime/outputs/research/global_throughput/cpu48-preparation-20261016/PROPOSED_CPU48_INDEPENDENT.sh
LOCK=$EXEC_ROOT/submission-once.lock
cd "$PROJECT"
printf '%s  %s\n' 9efd4ac017a892b8392fb060fe11a8e7b769a83796aa54644c03efae3b993775 "$PROPOSAL" | sha256sum -c -
mkdir "$LOCK" || { echo 'submission permanently claimed; reconcile only, never retry' >&2; exit 73; }
date -u +%FT%TZ > "$LOCK/request-start-utc.txt"
date +%FT%T%z > "$LOCK/request-start-local.txt"
printf '%s\n' 2b44546da83ebdda11c2f0071744b22e14d028d3 > "$LOCK/execution-commit.txt"
printf '%s\n' 'cnall12nodes/12tasks/4CPU,total48,0GPU,90min,nonexclusive,no-mem,no-requeue;worst72coreh,CNY3.60/5.04 unverified' > "$LOCK/approved-resources.txt"
export PATH="$EXEC_ROOT/compat-bin:$PATH"
printf '%s\n' "$PATH" > "$LOCK/PATH.txt"
set +e
bash "$PROPOSAL" > "$LOCK/sbatch.stdout" 2> "$LOCK/sbatch.stderr"
submission_exit=$?
set -e
printf '%s\n' "$submission_exit" > "$LOCK/sbatch-exit.txt"
date -u +%FT%TZ > "$LOCK/receipt-utc.txt"
cat "$LOCK/sbatch.stdout"
cat "$LOCK/sbatch.stderr" >&2
if [[ $submission_exit -eq 0 ]]; then
  job_id=$(awk '$1=="Submitted" && $2=="batch" && $3=="job" {print $4}' "$LOCK/sbatch.stdout")
  [[ $job_id =~ ^[1-9][0-9]*$ ]] || { echo 'receipt ambiguous; reconcile readonly, do not resubmit' >&2; exit 74; }
  printf '%s\n' "$job_id" > "$LOCK/job-id.txt.tmp"
  mv "$LOCK/job-id.txt.tmp" "$LOCK/job-id.txt"
  printf 'durable_job_id=%s\n' "$job_id"
  /rmprog/slurm/v22.05.7/bin/scontrol show job --details "$job_id" > "$LOCK/initial-scontrol.txt" || true
fi
printf 'submission_exit=%s\n' "$submission_exit"
exit "$submission_exit"
