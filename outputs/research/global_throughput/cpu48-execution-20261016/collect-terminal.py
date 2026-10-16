"""Collect only compact terminal evidence for the single failed launch."""
import json
import subprocess
from remote_ops import OUT, remote, copy

REMOTE_OUT = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu48-execution-20261016"


def main():
    copy(OUT / "collect-terminal.sh", REMOTE_OUT + "/collect-terminal.sh")
    stdout, _, _ = remote("bash '" + REMOTE_OUT + "/collect-terminal.sh'\n", "terminal-collection")
    result = subprocess.run(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-r",
        "cln01:" + REMOTE_OUT + "/terminal-15916204", str(OUT)], capture_output=True, timeout=55)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", "replace"))
    ledger_path = OUT / "authorization-ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger.update(state="terminal_failed_startup_TRES_field_parser", submission_count=1, remaining=0,
                  terminal_status="FAILED", exit_code="2:0", elapsed_seconds=1,
                  no_retry_or_resume=True, scientific_execution_reached=False,
                  remote_terminal_evidence=REMOTE_OUT + "/terminal-15916204")
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    copy(ledger_path, REMOTE_OUT + "/authorization-ledger.json")
    print(stdout)


if __name__ == "__main__":
    main()
