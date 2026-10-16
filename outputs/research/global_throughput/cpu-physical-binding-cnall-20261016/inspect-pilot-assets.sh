#!/bin/bash
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016
S=/rmprog/slurm/v22.05.7/bin
"$S/scontrol" show node ibc11b09n32,ibc12b03n02 > "$E/historical-candidate-nodes-current.txt"
"$S/squeue" -w ibc11b09n32,ibc12b03n02 -o '%.18i %.10P %.24j %.8u %.2t %.10M %.6D %R' > "$E/historical-candidate-queues-current.txt"
"$P/.venvs/orcjax_cpu/bin/python" -B - "$P" "$E" <<'PY'
from pathlib import Path
import datetime,hashlib,json,subprocess,sys
p,e=map(Path,sys.argv[1:]); c=p/'runtime/worktrees/global-throughput-cpu-scalar-pool-v3'
pin='bae03d9ef78726f00987737cdc58eac705a922ae'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=c).decode().strip()==pin
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=c).strip()
base=p/'runtime/outputs/research/global_throughput/cpu-scalar-pool-telemetry-fix-20261015/v3'
admission=base/'scalar-admission.json'; digest=hashlib.sha256(admission.read_bytes()).hexdigest()
assert digest=='259936bb09f5d0006895b1f5ae17fa298c0baada07edcb23b2355ed892ef796a'
target=json.loads((base/'target-verification.json').read_bytes())
assets={
    'prepared_input':p/'runtime/outputs/research/global_throughput/round4-inputs-remote-canonical/prepared_inputs_remote_64.pkl',
    'GPU_reference_dir':p/'runtime/outputs/research/global_throughput/gpu-round4/model',
    'CPU_scalar_reference_dir':p/'runtime/outputs/research/global_throughput/cpu48-b64-execution-v3-20261012/15820467/scalar',
    'scalar_admission':admission}
assert all(path.exists() for path in assets.values())
record={'schema':'cpu_binding_next_pilot_assets_v1','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'execution_commit':pin,'code_dir':str(c),'clean':True,
    'jax_orchidee_tree':subprocess.check_output(['git','rev-parse',pin+':jax_orchidee'],cwd=c).decode().strip(),
    'historical_physical_science_tree_oid':'75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba',
    'scalar_admission_sha256':digest,'asset_paths':{name:str(path) for name,path in assets.items()},
    'existing_target_verification_top_level_identity':{k:v for k,v in target.items() if k not in ('argv','normalized_parser') and not isinstance(v,(dict,list))},
    'asset_existence_only':True,'reference_arrays_opened':False,'bulk_reference_hashes_recomputed':False,
    'JAX_imported':False,'model_execution':False,'no_new_deployment_needed_if_placement_only':True}
(e/'pilot-asset-verification.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
print(json.dumps(record,sort_keys=True))
PY
cat "$E/historical-candidate-nodes-current.txt"
