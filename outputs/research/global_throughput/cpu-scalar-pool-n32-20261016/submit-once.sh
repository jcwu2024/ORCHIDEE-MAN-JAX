#!/bin/bash
# New explicit single n32 model-pilot grant; no automatic resubmission.
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-scalar-pool-n32-20261016
"$P/.venvs/orcjax_cpu/bin/python" -B - "$P" "$E" <<'PY'
from pathlib import Path
import datetime,hashlib,json,os,re,subprocess,sys
p,e=map(Path,sys.argv[1:]); proposal=p/'runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/PROPOSED_CPU4_N32_PILOT.sh'
registry_path=p/'runtime/deployment/registry.json'; key='global_cpu_scalar_pool_n32_single_20261016'
before=registry_path.read_bytes(); records=json.loads(before); assert key not in records
preflight=json.loads((e/'preflight.json').read_bytes()); assert preflight['registry_before_sha256']==hashlib.sha256(before).hexdigest()
assert hashlib.sha256(proposal.read_bytes()).hexdigest()=='3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc'
record={'schema':'cpu_scalar_pool_n32_single_submission_v1','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'authorized':True,'new_authorization_date':'2026-10-16','command':['bash',str(proposal)],
    'execution_commit':'bae03d9ef78726f00987737cdc58eac705a922ae',
    'proposal_sha256':'3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc',
    'cwd':str(p/'runtime/worktrees/global-throughput-cpu-scalar-pool-v3'),
    'partition':'cnall','nodelist':'ibc11b09n32','nodes':1,'tasks':1,'allocated_CPUs':4,'independent_B1_workers':4,'GPUs':0,'wall_seconds':5400,
    'exclusive':False,'no_requeue':True,'memory_reservation':None,
    'pool_start_concurrency':1,'pool_start_timeout_seconds':1200,'pool_command_timeout_seconds':300,
    'RSS_abort_GiB':64,'host_guard_GiB':64,'RLIMIT_AS':None,
    'worst_case_allocated_core_hours':6,'rates_verified':False,'worst_case_CNY_at_0_05':0.30,'worst_case_CNY_at_0_07':0.42,
    'paid_sbatch_invocations':1,'paid_submissions_remaining':0,'no_automatic_retry':True,
    'state':'single_attempt_consumed_before_sbatch','scientific_contract_changed':False}
with (e/'submission-attempt.json').open('x') as f: json.dump(record,f,indent=2,sort_keys=True); f.write('\n')
records[key]=record; tmp=Path(str(registry_path)+'.pool-n32-single.tmp')
with tmp.open('x') as f: json.dump(records,f,indent=2,sort_keys=True); f.write('\n')
assert registry_path.read_bytes()==before; os.replace(tmp,registry_path)
after=json.loads(registry_path.read_bytes()); assert all(after[k]==v for k,v in json.loads(before).items())
receipt={'schema':'cpu_scalar_pool_n32_registry_submission_v1','new_key':key,'prior_record_count':len(records)-1,
    'all_prior_records_unchanged':True,'registry_before_sha256':hashlib.sha256(before).hexdigest(),
    'registry_after_sha256':hashlib.sha256(registry_path.read_bytes()).hexdigest(),
    'paid_sbatch_invocations':1,'paid_submissions_remaining':0,'full_registry_copied':False}
(e/'registry-submission-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
print('new model grant attempt and independent registry persisted before the only invocation',flush=True)
r=subprocess.run(['bash',str(proposal)],cwd=record['cwd'],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
(e/'sbatch.stdout').write_bytes(r.stdout); (e/'sbatch.stderr').write_bytes(r.stderr)
record.update(returncode=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode())
if r.returncode==0 and re.fullmatch(r'[0-9]+(?:;[^\s]+)?\s*',record['stdout']):
    record['job_id']=record['stdout'].strip().split(';')[0]; record['state']='submitted_no_retry'
    (e/'job-id.txt').write_text(record['job_id']+'\n')
else: record['state']='failed_or_unknown_no_automatic_resubmit'
(e/'submission-result.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
print(json.dumps(record,sort_keys=True),flush=True)
if 'job_id' not in record: raise SystemExit(1)
PY
/rmprog/slurm/v22.05.7/bin/scontrol show job --details "$(cat "$E/job-id.txt")"
