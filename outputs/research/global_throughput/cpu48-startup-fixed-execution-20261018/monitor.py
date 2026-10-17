"""One read-only snapshot of the single recorded job; no scheduler mutation."""
import json
import sys
from remote_ops import OUT, remote


def main():
    ledger = json.loads((OUT / "authorization-ledger.json").read_text(encoding="utf-8"))
    job = ledger["job_id"]
    assert job == "15941055" and ledger["remaining"] == 0
    label = sys.argv[1] if len(sys.argv) == 2 else "monitor"
    root = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX"
    run = root + "/runtime/outputs/research/global_throughput/server-benchmark/cpu48-independent-" + job
    stdout, _, _ = remote(f'''set -u
printf 'remote_utc='; date -u +%FT%TZ
printf 'squeue_begin\n'
/rmprog/slurm/v22.05.7/bin/squeue -j {job} -h -o '%i|%T|%R|%M|%l|%D|%C' || true
printf 'scontrol_begin\n'
/rmprog/slurm/v22.05.7/bin/scontrol show job --details {job} || true
printf 'sacct_parent_begin\n'
/rmprog/slurm/v22.05.7/bin/sacct -X -j {job} -P -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocCPUS,NNodes,NodeList,AllocTRES,TotalCPU,UserCPU,SystemCPU,Submit,Start,End,TimelimitRaw || true
printf 'protocol_files_begin\n'
if [[ -d '{run}' ]]; then
  find '{run}' -maxdepth 1 -type f -printf '%f\n' | sort
fi
printf 'stdout_tail_begin\n'
if [[ -f '{root}/runtime/logs/global_cpu48_independent_{job}.txt' ]]; then
  tail -n 12 '{root}/runtime/logs/global_cpu48_independent_{job}.txt'
fi
''', label)
    print(stdout[:4500] + "\n[full snapshot saved locally]\n" + stdout[-1800:])


if __name__ == "__main__":
    main()
