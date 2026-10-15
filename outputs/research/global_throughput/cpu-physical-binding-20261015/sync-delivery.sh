#!/bin/bash
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015
cd "$E"
sha256sum -c delivery-payload.sha256
"$P/.venvs/orcjax_cpu/bin/python" -B - "$E" <<'PY'
from pathlib import Path
import sys, tarfile
e = Path(sys.argv[1]).resolve()
with tarfile.open(e / 'delivery-payload.tar.gz') as stream:
    for member in stream.getmembers():
        path = (e / member.name).resolve()
        assert e in path.parents and member.isfile(), member.name
    stream.extractall(e, filter='data')
PY
bash -n "$P/runtime/worktrees/global-cpu-physical-binding-v2/scripts/hpc/slurm_global_cpu_binding_diagnostic.sh"
bash -n "$E/PROPOSED_CNALL_DIAGNOSTIC.sh"
"$P/.venvs/orcjax_cpu/bin/python" -B "$E/verify_delivery.py"
