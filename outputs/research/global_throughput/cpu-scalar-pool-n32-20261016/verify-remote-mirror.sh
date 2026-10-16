#!/bin/bash
# Metadata-only final source/target checks; never execute benchmark or scheduler actions.
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-scalar-pool-n32-20261016
bash -n "$E/collect-model.sh"
"$P/.venvs/orcjax_cpu/bin/python" -B - "$P" "$E" <<'PY'
from pathlib import Path
import datetime,hashlib,json,subprocess,sys
p,e=map(Path,sys.argv[1:])
expected=json.loads((e/'mirror-expected-manifest.json').read_bytes())
(e/'model-receipts').mkdir(exist_ok=True)
for name in ['model-terminal-sacct.psv','model-terminal-parent.psv','model-registry-terminal-receipt.json']:
    source=e/name; target=e/'model-receipts'/name
    if target.exists(): assert source.read_bytes()==target.read_bytes()
    else: target.write_bytes(source.read_bytes())
verified=[]
for item in expected['files']:
    path=e/item['relative_path']; data=path.read_bytes()
    assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],item
    verified.append({**item,'remote_target':str(path)})
cwd=p/'runtime/worktrees/global-throughput-cpu-scalar-pool-v3'
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=cwd).decode().strip()
assert head=='bae03d9ef78726f00987737cdc58eac705a922ae'
assert not subprocess.check_output(['git','status','--porcelain'],cwd=cwd)
records=json.loads((p/'runtime/deployment/registry.json').read_bytes())
keys=['global_cpu_physical_binding_cnall_single_20261016','global_cpu_scalar_pool_n32_single_20261016']
for key in keys:
    value=records[key]
    assert value['terminal'] and value['paid_sbatch_invocations']==1 and value['paid_submissions_remaining']==0
result={'schema':'cpu_scalar_pool_n32_final_smallfile_mirror_verification_v1',
    'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':verified,'all_local_source_remote_target_bytes_and_sha_match':True,
    'execution_commit':head,'execution_worktree_clean':True,'collector_bash_syntax':'passed',
    'own_registry_keys_terminal_submission1_remaining0':keys,'unrelated_registry_record_count':len(records)-2,
    'registry_mutated_by_this_check':False,'scientific_arrays_opened_or_hashed':False,'new_jobs_submitted':0}
(e/'mirror-verification.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps(result,sort_keys=True))
PY
