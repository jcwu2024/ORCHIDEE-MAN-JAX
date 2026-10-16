#!/bin/bash
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016
cd "$E"
sha256sum -c delivery-payload.sha256
"$P/.venvs/orcjax_cpu/bin/python" -B - "$E" <<'PY'
from pathlib import Path
import sys,tarfile
e=Path(sys.argv[1]).resolve()
with tarfile.open(e/'delivery-payload.tar.gz') as stream:
    for member in stream.getmembers():
        path=(e/member.name).resolve(); assert e in path.parents and member.isfile(),member.name
    stream.extractall(e,filter='data')
PY
bash -n "$E/PROPOSED_CPU4_N32_PILOT.sh"
"$P/.venvs/orcjax_cpu/bin/python" -B "$E/verify-delivery.py"
