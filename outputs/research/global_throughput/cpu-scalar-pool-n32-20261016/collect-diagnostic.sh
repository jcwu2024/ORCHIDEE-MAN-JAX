#!/bin/bash
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-scalar-pool-n32-20261016
S=/rmprog/slurm/v22.05.7/bin
"$S/sacct" -j 15895364 -n -P -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,NodeList,TotalCPU,CPUTimeRAW,Submit,Start,End > "$E/diagnostic-terminal-sacct.psv"
"$P/.venvs/orcjax_cpu/bin/python" -B - "$P" "$E" <<'PY'
from pathlib import Path
import datetime,hashlib,json,os,sys,tarfile
p,e=map(Path,sys.argv[1:]); old=p/'runtime/outputs/research/global_throughput/cpu-physical-binding-20261015'; run=old/'cnall-v2'
rows=[line.split('|') for line in (e/'diagnostic-terminal-sacct.psv').read_text().splitlines() if line]
parent=next(row for row in rows if row[0]=='15895364'); assert parent[1]=='COMPLETED' and parent[3]=='6'
variants=[]
statuses=dict(line.split('\t') for line in (run/'variant-exit-codes.tsv').read_text().splitlines())
for name in ['batch','current-cores','unbound','unbound-selected']:
    data=json.loads((run/(name+'.json')).read_bytes())
    variants.append({k:data.get(k) for k in ['label','task_affinity','task_unique_physical_keys','allocation_physical_keys','step_physical_keys','physical_model_admission','selection','selected_task_affinity','error']})
    variants[-1]['label']=name; variants[-1]['exit_code']=int(statuses.get(name,'0'))
result={'schema':'cpu_binding_n24_terminal_result_v1','job_id':'15895364','state':parent[1],'exit_code':parent[2],
    'full_parent_elapsed_seconds':int(parent[3]),'allocated_CPUs':int(parent[4]),'AllocTRES':parent[5],'node':parent[6],
    'variants':variants,'model_execution':False,'JAX_imported':False,
    'accounting':{'counted_parent_once':True,'allocated_core_hours':int(parent[3])*int(parent[4])/3600,
        'CNY_at_0_05':int(parent[3])*int(parent[4])/3600*.05,'CNY_at_0_07':int(parent[3])*int(parent[4])/3600*.07,
        'rates_verified':False,'model_parent_cost_combined':False}}
(e/'diagnostic-result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
registry_path=p/'runtime/deployment/registry.json'; before=registry_path.read_bytes(); records=json.loads(before)
key='global_cpu_physical_binding_cnall_single_20261016'; original=records[key]
assert original['paid_sbatch_invocations']==1 and original['paid_submissions_remaining']==0
records[key]=dict(original,state='closed_completed_diagnostic_with_variant_failure',scheduler_state=parent[1],terminal=True,
    job_id='15895364',ElapsedRaw=int(parent[3]),actual_allocated_CPUs=int(parent[4]),actual_AllocTRES=parent[5],
    variant_exit_codes=statuses,accounting=result['accounting'])
tmp=Path(str(registry_path)+'.n24-terminal.tmp')
with tmp.open('x') as f: json.dump(records,f,indent=2,sort_keys=True); f.write('\n')
assert registry_path.read_bytes()==before; os.replace(tmp,registry_path)
after=json.loads(registry_path.read_bytes()); assert all(after[k]==v for k,v in json.loads(before).items() if k!=key)
receipt={'schema':'cpu_binding_n24_terminal_registry_receipt_v1','new_key':key,'record':records[key],
    'all_other_records_unchanged':True,'other_record_count':len(records)-1,'full_registry_copied':False,
    'registry_after_sha256':hashlib.sha256(registry_path.read_bytes()).hexdigest()}
(e/'diagnostic-registry-terminal-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
entries=[(path,'diagnostic-15895364/'+path.relative_to(run).as_posix()) for path in sorted(run.rglob('*')) if path.is_file()]
entries += [(old/'cnall-v2-15895364.log','diagnostic-15895364/job.log')]
manifest={'schema':'cpu_binding_n24_terminal_source_manifest_v1','job_id':'15895364','files':[
    {'name':name,'remote_source':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path,name in entries]}
(e/'diagnostic-source-manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
with tarfile.open(e/'diagnostic-evidence.tar.gz','w:gz') as stream:
    for path,name in entries: stream.add(path,arcname=name)
    for name in ['diagnostic-source-manifest.json','diagnostic-result.json','diagnostic-terminal-sacct.psv','diagnostic-registry-terminal-receipt.json']: stream.add(e/name,arcname=name)
print(json.dumps(result,sort_keys=True))
print('diagnostic_archive_sha256='+hashlib.sha256((e/'diagnostic-evidence.tar.gz').read_bytes()).hexdigest())
PY
