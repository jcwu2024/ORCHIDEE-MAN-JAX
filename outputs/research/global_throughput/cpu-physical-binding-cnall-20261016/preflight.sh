#!/bin/bash
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016
OLD=$P/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015
C=$P/runtime/worktrees/global-cpu-physical-binding-v2
S=/rmprog/slurm/v22.05.7/bin
[[ $(realpath -m "$E") == "$P/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016" ]]
mkdir -p "$E"
[[ ! -e $E/submission-attempt.json && ! -e $E/job-id.txt && ! -e $OLD/cnall-v2 ]]
"$S/scontrol" show node ibc11b02n24 > "$E/target-node-before.txt"
"$S/scontrol" show partition cnall > "$E/partition-before.txt"
"$S/squeue" -w ibc11b02n24 -o '%.18i %.10P %.24j %.8u %.2t %.10M %.6D %R' > "$E/target-node-queue-before.txt"
"$S/squeue" -u liwei -n orchjax-cpu-bind -h -o '%i|%j|%T|%N|%Z' > "$E/diagnostic-queue-before.psv"
"$S/sacct" -S 2026-10-16T00:00:00 --name=orchjax-cpu-bind -X -n -P -o JobIDRaw,JobName,State,Submit,Start,NodeList,WorkDir > "$E/diagnostic-today-before.psv"
[[ ! -s $E/diagnostic-queue-before.psv && ! -s $E/diagnostic-today-before.psv ]]
bash -n "$C/scripts/hpc/slurm_global_cpu_binding_diagnostic.sh"
bash -n "$OLD/PROPOSED_CNALL_DIAGNOSTIC.sh"
bash "$OLD/PROPOSED_CNALL_DIAGNOSTIC.sh" --dry-run > "$E/authorized-target-dry-run.txt"
"$P/.venvs/orcjax_cpu/bin/python" -B - "$P" "$E" "$OLD" "$C" <<'PY'
from pathlib import Path
import datetime,hashlib,json,subprocess,sys
p,e,old,c=map(Path,sys.argv[1:]); expected='e5d4d858a7fa760b2739da47489f01222bead021'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=c).decode().strip()==expected
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=c).strip()
pin=json.loads((old/'execution-code-pin-v2.json').read_bytes())
assert pin['execution_commit']==expected
for item in pin['files']:
    assert sha(c/item['path'])==item['sha256']
    assert subprocess.check_output(['git','show',expected+':'+item['path']],cwd=c)==(c/item['path']).read_bytes()
assert sha(old/'PROPOSED_CNALL_DIAGNOSTIC.sh')=='886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d'
registry_bytes=(p/'runtime/deployment/registry.json').read_bytes(); registry=json.loads(registry_bytes)
key='global_cpu_physical_binding_cnall_single_20261016'; assert key not in registry
record={'schema':'cpu_binding_cnall_preflight_v1','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'execution_commit':expected,'clean':True,'source_files':pin['files'],
    'proposal_sha256':sha(old/'PROPOSED_CNALL_DIAGNOSTIC.sh'),
    'no_prior_run_root':not (old/'cnall-v2').exists(),'no_prior_attempt':not (e/'submission-attempt.json').exists(),
    'no_same_named_active_or_today_job':True,'prior_registry_record_count':len(registry),
    'registry_before_sha256':hashlib.sha256(registry_bytes).hexdigest(),
    'new_registry_key_absent':True,'new_registry_key':key,'JAX_imported':False,'model_execution':False}
(e/'preflight.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
print(json.dumps(record,sort_keys=True))
PY
cat "$E/target-node-before.txt"
