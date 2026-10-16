"""Invoke permanent-lock remote submission wrapper once; never auto-retry."""
import json
from remote_ops import OUT, remote, copy

REMOTE_OUT = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu48-execution-20261016"


def main():
    ledger_path = OUT / "authorization-ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["submission_count"] == 0 and ledger["remaining"] == 1
    assert not (OUT / "submission-attempt-started.json").exists()
    copy(OUT / "submit-once.sh", REMOTE_OUT + "/submit-once.sh")
    # An uncertain transport return is already an attempt, not permission to
    # invoke this script again. Durable remote lock/receipt is the authority.
    (OUT / "submission-attempt-started.json").write_text(json.dumps({"remote_script": REMOTE_OUT + "/submit-once.sh",
        "reconcile_on_missing_receipt": True, "no_automatic_retry": True}, indent=2) + "\n", encoding="utf-8")
    stdout, stderr, code = remote("bash '" + REMOTE_OUT + "/submit-once.sh'\n", "single-submission", check=False)
    ledger.update(submission_count=1, remaining=0, submission_wrapper_exit=code,
                  state="receipt_needs_readonly_reconciliation" if code else "submitted")
    matches = [line.split("=", 1)[1] for line in stdout.splitlines() if line.startswith("durable_job_id=")]
    if len(matches) == 1 and matches[0].isdigit():
        ledger["job_id"] = matches[0]
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(stdout)
    if code:
        print(stderr)


if __name__ == "__main__":
    main()
