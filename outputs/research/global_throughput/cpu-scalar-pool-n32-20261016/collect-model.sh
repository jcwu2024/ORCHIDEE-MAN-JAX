#!/bin/bash
# Terminal-only bounded metadata collection; no model/reference load or job action.
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-scalar-pool-n32-20261016
S=/rmprog/slurm/v22.05.7/bin
"$S/sacct" -j 15897520 -n -P -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,NodeList,TotalCPU,CPUTimeRAW,Submit,Start,End,MaxRSS,MaxVMSize > "$E/model-terminal-sacct.psv"
"$P/.venvs/orcjax_cpu/bin/python" -B - "$P" "$E" "$S" <<'PY'
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys,tarfile
p,e,s=map(Path,sys.argv[1:]); job='15897520'
rows=[line.split('|') for line in (e/'model-terminal-sacct.psv').read_text().splitlines() if line]
parents=[row for row in rows if row[0]==job]; assert len(parents)==1
parent=parents[0]; assert parent[1] in {'COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'}, parent
(e/'model-terminal-parent.psv').write_text('|'.join(parent)+'\n')
control=subprocess.run([str(s/'scontrol'),'show','job','--details',job],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
(e/'model-terminal-scontrol.txt').write_bytes(control.stdout)
(e/'model-terminal-scontrol.stderr').write_bytes(control.stderr)
cwd=p/'runtime/worktrees/global-throughput-cpu-scalar-pool-v3'
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=cwd).decode().strip()
status=subprocess.check_output(['git','status','--porcelain'],cwd=cwd).decode()
assert head=='bae03d9ef78726f00987737cdc58eac705a922ae' and not status
run=p/f'runtime/outputs/research/global_throughput/server-benchmark/cpu4-{job}'
report_path=run/'pool4/report.json'; report=json.loads(report_path.read_bytes()) if report_path.exists() else {}
elapsed,cpus=int(parent[3]),int(parent[4]); core_hours=elapsed*cpus/3600
terminal={'schema':'cpu_scalar_pool_n32_terminal_receipt_v1','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'job_id':job,'scheduler_state':parent[1],'ExitCode':parent[2],'ElapsedRaw':elapsed,'AllocCPUS':cpus,'AllocTRES':parent[5],
    'node':parent[6],'TotalCPU':parent[7],'Submit':parent[9],'Start':parent[10],'End':parent[11],
    'scontrol_returncode':control.returncode,'execution_commit':head,'execution_worktree_clean':not status,
    'report_status':report.get('status'),'report_message':report.get('message'),
    'measurement_status':report.get('measurement_status'),'all_required_stages_complete':report.get('all_required_stages_complete',False),
    'scientific_acceptance':False,'accounting':{'full_parent_counted_once':True,'allocated_core_hours':core_hours,
        'CNY_at_0_05':core_hours*.05,'CNY_at_0_07':core_hours*.07,'rates_verified':False,'diagnostic_parent_combined':False}}
(e/'model-terminal-receipt.json').write_text(json.dumps(terminal,indent=2,sort_keys=True)+'\n')
registry_path=p/'runtime/deployment/registry.json'; before=registry_path.read_bytes(); records=json.loads(before)
key='global_cpu_scalar_pool_n32_single_20261016'; original=records[key]
assert original['paid_sbatch_invocations']==1 and original['paid_submissions_remaining']==0
records[key]=dict(original,state='closed_terminal_'+parent[1].lower(),terminal=True,job_id=job,
    scheduler_state=parent[1],ExitCode=parent[2],ElapsedRaw=elapsed,actual_AllocCPUS=cpus,actual_AllocTRES=parent[5],
    report_status=report.get('status'),report_message=report.get('message'),scientific_acceptance=False,accounting=terminal['accounting'])
tmp=Path(str(registry_path)+'.n32-terminal.tmp')
with tmp.open('x') as f: json.dump(records,f,indent=2,sort_keys=True); f.write('\n')
assert registry_path.read_bytes()==before; os.replace(tmp,registry_path)
after=json.loads(registry_path.read_bytes()); assert all(after[k]==v for k,v in json.loads(before).items() if k!=key)
registry_receipt={'schema':'cpu_scalar_pool_n32_terminal_registry_receipt_v1','new_key':key,'record':records[key],
    'all_other_records_unchanged_during_this_update':True,'other_record_count':len(records)-1,
    'other_own_record_updated_separately':'global_cpu_physical_binding_cnall_single_20261016',
    'unrelated_records_preserved_across_both_terminal_updates':len(records)-2,
    'full_registry_copied':False,'registry_after_sha256':hashlib.sha256(registry_path.read_bytes()).hexdigest()}
(e/'model-registry-terminal-receipt.json').write_text(json.dumps(registry_receipt,indent=2,sort_keys=True)+'\n')
entries=[]; inventory=[]
for path in sorted(run.rglob('*')):
    if not path.is_file(): continue
    rel=path.relative_to(run).as_posix(); size=path.stat().st_size
    selected='scalar-worker-cache' not in path.parts and path.suffix in {'.json','.jsonl','.log','.txt','.stderr'}
    inventory.append({'relative_path':rel,'bytes':size,'metadata_collected':selected})
    if selected:
        assert size<=32*1024*1024, (path,size)
        entries.append((path,'model-'+job+'/'+rel))
entries.append((p/f'runtime/logs/global_scalar_pool_{job}.txt','model-'+job+'/job.log'))
receipt_names=['preflight.json','submission-attempt.json','submission-result.json','registry-submission-receipt.json',
    'sbatch.stdout','sbatch.stderr','job-id.txt','model-terminal-sacct.psv','model-terminal-parent.psv',
    'model-terminal-scontrol.txt','model-terminal-scontrol.stderr','model-terminal-receipt.json','model-registry-terminal-receipt.json']
for name in receipt_names:
    path=e/name; assert path.is_file(),path
    entries.append((path,'model-receipts/'+name))
manifest={'schema':'cpu_scalar_pool_n32_metadata_source_manifest_v1','job_id':job,'scientific_arrays_downloaded':False,
    'old_references_opened_or_bulk_hashed':False,'inventory':inventory,
    'files':[{'name':name,'remote_source':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path,name in entries]}
(e/'model-source-manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
with tarfile.open(e/'model-evidence.tar.gz','w:gz') as stream:
    for path,name in entries: stream.add(path,arcname=name)
    stream.add(e/'model-source-manifest.json',arcname='model-source-manifest.json')
print(json.dumps(terminal,sort_keys=True))
print('model_archive_sha256='+hashlib.sha256((e/'model-evidence.tar.gz').read_bytes()).hexdigest())
print('metadata_files='+str(len(entries)))
PY
