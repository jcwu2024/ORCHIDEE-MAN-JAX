"""Read current management protocol, registry, scheduler and path state; no compute."""
from concurrent.futures import ThreadPoolExecutor
from remote_ops import remote

PROJECT = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX"


def main():
    queries = {
        "deployment-readme-current": f"set -euo pipefail\ncat '{PROJECT}/runtime/deployment/README.md'\n",
        "deployment-registry-current": f"set -euo pipefail\ncat '{PROJECT}/runtime/deployment/registry.json'\n",
        "scheduler-and-paths-before": f'''set -euo pipefail
date -u +%FT%TZ
hostname
/usr/bin/git --version
/bin/bash --version
for path in '{PROJECT}/runtime/worktrees/global-throughput-cpu48-startup-fix-20261017' '{PROJECT}/runtime/outputs/research/global_throughput/cpu48-startup-fixed-execution-20261018' '{PROJECT}/runtime/outputs/research/global_throughput/cpu48-startup-fix-20261017/scalar-admission.json' '{PROJECT}/runtime/outputs/research/global_throughput/cpu48-startup-fix-20261017/PROPOSED_CPU48_STARTUP_FIXED.sh'; do
  if [[ -e $path ]]; then printf 'exists %s\\n' "$path"; else printf 'absent %s\\n' "$path"; fi
done
/rmprog/slurm/v22.05.7/bin/sinfo -N -p cnall -o '%N|%T|%C|%m'
/rmprog/slurm/v22.05.7/bin/squeue -u liwei -o '%i|%P|%T|%D|%C|%R'
/rmprog/slurm/v22.05.7/bin/scontrol show partition cnall
'''}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {name: pool.submit(remote, query, name) for name, query in queries.items()}
        for name, future in futures.items():
            stdout, _, _ = future.result()
            print(name + "\n" + stdout)


if __name__ == "__main__":
    main()
