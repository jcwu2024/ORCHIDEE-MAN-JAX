"""Update only this execution's registry record, preserving every other value."""
import json
from remote_ops import OUT, REMOTE_OUT, remote

ledger=json.loads((OUT/'authorization-ledger.json').read_text(encoding='utf-8'))
payload={k:ledger[k] for k in ('state','submission_count','remaining','job_id')}
payload.update({k:ledger[k] for k in ('terminal','scheduler_state','exit_code','elapsed_seconds','accounting',
    'measurement_complete','scientific_acceptance','gate_counts_actual','not_reached','cleanup_certified') if k in ledger})
script=f'''import datetime,json,os
from pathlib import Path
registry=Path('/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/deployment/registry.json')
root=Path('{REMOTE_OUT}')
raw=registry.read_bytes(); before=json.loads(raw.decode('utf-8'))
key='global_cpu48_startup_fixed_single_20261018'
assert before[key]['execution_commit']=='d47ecd91870b1f4d88c70758c8da7e3e341690bb'
assert before[key].get('job_id','15941055')=='15941055'
after=dict(before); record=dict(before[key]); record.update(json.loads({json.dumps(json.dumps(payload))})); record['utc']=datetime.datetime.utcnow().isoformat()+'Z'; after[key]=record
assert all(after[k]==v for k,v in before.items() if k!=key)
tmp=registry.with_name('registry.json.cpu48-15941055-phase.tmp')
with tmp.open('x') as f: json.dump(after,f,indent=2,sort_keys=True);f.write('\\n')
assert registry.read_bytes()==raw
os.rename(str(tmp),str(registry))
(root/'registry-current.json').write_bytes(registry.read_bytes())
print(json.dumps(record,sort_keys=True))
'''
stdout,_,_=remote("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/.venvs/orcjax_cpu/bin/python -B - <<'PY'\n"+script+'\nPY\n','registry-phase-'+ledger['state'])
print(stdout)
