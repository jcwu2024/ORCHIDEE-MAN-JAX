#!/bin/bash
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-scalar-pool-n32-20261016
C=$P/runtime/worktrees/global-throughput-cpu-scalar-pool-v3
PROPOSAL=$P/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/PROPOSED_CPU4_N32_PILOT.sh
S=/rmprog/slurm/v22.05.7/bin
[[ $(realpath -m "$E") == "$P/runtime/outputs/research/global_throughput/cpu-scalar-pool-n32-20261016" ]]
mkdir -p "$E"
[[ ! -e $E/submission-attempt.json && ! -e $E/job-id.txt ]]
"$S/scontrol" show node ibc11b09n32 > "$E/node-before.txt"
"$S/scontrol" show partition cnall > "$E/partition-before.txt"
"$S/squeue" -w ibc11b09n32 -o '%.18i %.10P %.24j %.8u %.2t %.10M %.10l %R' > "$E/queue-before.txt"
"$S/squeue" -u liwei -n orchjax-srv-cpu4 -h -o '%i|%j|%T|%N|%Z' > "$E/same-named-active-before.psv"
"$S/sacct" -S 2026-10-16T00:00:00 --name=orchjax-srv-cpu4 -X -n -P -o JobIDRaw,JobName,State,Submit,Start,NodeList,WorkDir > "$E/same-named-today-before.psv"
[[ ! -s $E/same-named-active-before.psv && ! -s $E/same-named-today-before.psv ]]
if "$S/scontrol" show job --details 15895364 > "$E/diagnostic-current-scontrol.txt" 2> "$E/diagnostic-current-scontrol.stderr"; then
  printf '0\n' > "$E/diagnostic-current-scontrol.status"
else
  printf '%s\n' "$?" > "$E/diagnostic-current-scontrol.status"
fi
"$S/sacct" -j 15895364 -n -P -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,NodeList,Submit,Start,End > "$E/diagnostic-current-sacct.psv"
bash -n "$PROPOSAL"
bash "$PROPOSAL" --dry-run > "$E/authorized-target-dry-run.txt"
"$P/.venvs/orcjax_cpu/bin/python" -B - "$P" "$E" "$C" "$PROPOSAL" <<'PY'
from pathlib import Path
import datetime,hashlib,json,subprocess,sys
p,e,c,proposal=map(Path,sys.argv[1:]); expected='bae03d9ef78726f00987737cdc58eac705a922ae'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=c).decode().strip()==expected
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=c).strip()
assert sha(proposal)=='3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc'
admission=p/'runtime/outputs/research/global_throughput/cpu-scalar-pool-telemetry-fix-20261015/v3/scalar-admission.json'
assert sha(admission)=='259936bb09f5d0006895b1f5ae17fa298c0baada07edcb23b2355ed892ef796a'
assert subprocess.check_output(['git','rev-parse','HEAD:jax_orchidee'],cwd=c).decode().strip()=='75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba'
paths=[p/'runtime/outputs/research/global_throughput/round4-inputs-remote-canonical/prepared_inputs_remote_64.pkl',
    p/'runtime/outputs/research/global_throughput/gpu-round4/model',
    p/'runtime/outputs/research/global_throughput/cpu48-b64-execution-v3-20261012/15820467/scalar',
    c/'configs/orchidee_man_250919.yaml',c/'scripts/hpc/slurm_global_server_cpu_4core.sh']
assert all(path.exists() for path in paths)
registry_bytes=(p/'runtime/deployment/registry.json').read_bytes(); registry=json.loads(registry_bytes)
key='global_cpu_scalar_pool_n32_single_20261016'; assert key not in registry
record={'schema':'cpu_scalar_pool_n32_preflight_v1','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'execution_commit':expected,'clean':True,'physical_tree_oid':'75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba',
    'proposal_sha256':sha(proposal),'scalar_admission_sha256':sha(admission),
    'required_asset_paths_exist':True,'bulk_reference_hashes_recomputed':False,'scientific_arrays_opened':False,
    'no_prior_local_attempt':True,'no_same_named_active_or_today_job':True,
    'new_registry_key':key,'prior_registry_record_count':len(registry),'registry_before_sha256':hashlib.sha256(registry_bytes).hexdigest(),
    'JAX_imported':False,'model_execution':False}
(e/'preflight.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
print(json.dumps(record,sort_keys=True))
PY
cat "$E/node-before.txt"
cat "$E/diagnostic-current-sacct.psv"
