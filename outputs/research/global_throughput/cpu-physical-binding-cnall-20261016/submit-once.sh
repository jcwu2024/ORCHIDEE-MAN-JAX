#!/bin/bash
# Only the new explicit 2026-10-16 single diagnostic authorization.
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016
"$P/.venvs/orcjax_cpu/bin/python" -B - "$P" "$E" <<'PY'
from pathlib import Path
import datetime,hashlib,json,os,re,subprocess,sys
p,e=map(Path,sys.argv[1:]); old=p/'runtime/outputs/research/global_throughput/cpu-physical-binding-20261015'
proposal=old/'PROPOSED_CNALL_DIAGNOSTIC.sh'; registry_path=p/'runtime/deployment/registry.json'
key='global_cpu_physical_binding_cnall_single_20261016'
expected='e5d4d858a7fa760b2739da47489f01222bead021'
assert hashlib.sha256(proposal.read_bytes()).hexdigest()=='886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d'
before=registry_path.read_bytes(); records=json.loads(before); assert key not in records
preflight=json.loads((e/'preflight.json').read_bytes())
assert preflight['registry_before_sha256']==hashlib.sha256(before).hexdigest()
assert not (old/'cnall-v2').exists()
record={'schema':'cpu_binding_cnall_single_submission_v1','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'new_authorization_date':'2026-10-16','authorized':True,'execution_commit':expected,
    'proposal_sha256':'886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d',
    'command':['bash',str(proposal)],'cwd':str(p/'runtime/worktrees/global-cpu-physical-binding-v2'),
    'partition':'cnall','nodelist':'ibc11b02n24','nodes':1,'tasks':1,'billable_CPUs':4,'GPUs':0,'wall_seconds':300,
    'exclusive':False,'no_requeue':True,'memory_reservation':None,
    'worst_case_allocated_core_hours':4*300/3600,'rates_verified':False,
    'worst_case_CNY_at_0_05':4*300/3600*.05,'worst_case_CNY_at_0_07':4*300/3600*.07,
    'paid_sbatch_invocations':1,'paid_submissions_remaining':0,'no_automatic_retry':True,
    'state':'single_attempt_consumed_before_sbatch','JAX_imported':False,'model_execution':False}
with (e/'submission-attempt.json').open('x') as f: json.dump(record,f,indent=2,sort_keys=True); f.write('\n')
records[key]=record
tmp=Path(str(registry_path)+'.binding-cnall-20261016.tmp')
with tmp.open('x') as f: json.dump(records,f,indent=2,sort_keys=True); f.write('\n')
assert registry_path.read_bytes()==before
os.replace(tmp,registry_path)
after=json.loads(registry_path.read_bytes()); assert all(after[k]==v for k,v in json.loads(before).items())
receipt={'schema':'cpu_binding_cnall_registry_submission_receipt_v1','new_key':key,
    'prior_record_count':len(records)-1,'all_prior_records_unchanged':True,
    'registry_before_sha256':hashlib.sha256(before).hexdigest(),
    'registry_after_sha256':hashlib.sha256(registry_path.read_bytes()).hexdigest(),
    'paid_sbatch_invocations':1,'paid_submissions_remaining':0,'full_registry_copied':False}
(e/'registry-submission-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
print('single attempt and independent registry record persisted; invoking approved command once',flush=True)
r=subprocess.run(['bash',str(proposal)],cwd=record['cwd'],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
(e/'sbatch.stdout').write_bytes(r.stdout); (e/'sbatch.stderr').write_bytes(r.stderr)
record.update(returncode=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode())
if r.returncode==0 and re.fullmatch(r'[0-9]+(?:;[^\s]+)?\s*',record['stdout']):
    record['job_id']=record['stdout'].strip().split(';')[0]; record['state']='submitted_no_retry'
    (e/'job-id.txt').write_text(record['job_id']+'\n')
else:
    record['state']='failed_or_unknown_no_automatic_resubmit'
(e/'submission-result.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
print(json.dumps(record,sort_keys=True),flush=True)
if 'job_id' not in record: raise SystemExit(1)
PY
/rmprog/slurm/v22.05.7/bin/scontrol show job --details "$(cat "$E/job-id.txt")"
