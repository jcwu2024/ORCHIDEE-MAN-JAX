#!/bin/bash
# One read-only final scheduler/occupancy snapshot, then compact evidence copy.
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
E=$P/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016
OLD=$P/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015
S=/rmprog/slurm/v22.05.7/bin
date -u +%FT%TZ > "$E/final-snapshot-utc.txt"
if "$S/scontrol" show job --details 15895364 > "$E/job-scontrol-final.txt" 2> "$E/job-scontrol-final.stderr"; then
  printf '0\n' > "$E/job-scontrol-final.status"
else
  printf '%s\n' "$?" > "$E/job-scontrol-final.status"
fi
"$S/sacct" -j 15895364 --noheader --parsable2 --format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,NodeList,TotalCPU,CPUTimeRAW,Submit,Start,End > "$E/sacct-all.psv"
awk -F'|' '$1 == "15895364"' "$E/sacct-all.psv" > "$E/sacct-parent.psv"
"$S/scontrol" show node ibc11b02n24 > "$E/target-node-final.txt"
"$S/squeue" -w ibc11b02n24 -o '%.18i %.10P %.24j %.8u %.2t %.10M %.10l %R' > "$E/target-queue-final.txt"
"$S/squeue" -w ibc11b02n24 -h -o '%i' > "$E/occupying-job-ids.txt"
: > "$E/occupying-jobs-scontrol.txt"
while IFS= read -r jid; do
  [[ $jid =~ ^[0-9]+$ ]] || continue
  [[ $jid != 15895364 ]] || continue
  "$S/scontrol" show job --details "$jid" >> "$E/occupying-jobs-scontrol.txt"
done < "$E/occupying-job-ids.txt"
"$P/.venvs/orcjax_cpu/bin/python" -B - "$P" "$E" "$OLD" <<'PY'
from pathlib import Path
import datetime,hashlib,json,os,sys,tarfile
p,e,old=map(Path,sys.argv[1:]); rows=[line.split('|') for line in (e/'sacct-parent.psv').read_text().splitlines() if line]
assert len(rows)==1 and rows[0][0]=='15895364'
row=rows[0]; state=row[1]; terminal=state not in ('PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED')
registry_path=p/'runtime/deployment/registry.json'; before=registry_path.read_bytes(); records=json.loads(before)
key='global_cpu_physical_binding_cnall_single_20261016'; prior=records[key]
assert prior['paid_sbatch_invocations']==1 and prior['paid_submissions_remaining']==0
result=json.loads((e/'submission-result.json').read_bytes()); assert result['job_id']=='15895364'
record=dict(prior,job_id='15895364',scheduler_state=state,terminal=terminal,
    state='closed_terminal_diagnostic' if terminal else 'submitted_pending_no_retry',
    final_snapshot_utc=(e/'final-snapshot-utc.txt').read_text().strip())
if terminal:
    record['ElapsedRaw']=int(row[3]); record['actual_allocated_CPUs']=int(row[4]); record['actual_AllocTRES']=row[5]
records[key]=record; tmp=Path(str(registry_path)+'.binding-cnall-final.tmp')
with tmp.open('x') as f: json.dump(records,f,indent=2,sort_keys=True); f.write('\n')
assert registry_path.read_bytes()==before; os.replace(tmp,registry_path)
after=json.loads(registry_path.read_bytes()); assert all(after[k]==v for k,v in json.loads(before).items() if k!=key)
receipt={'schema':'cpu_binding_cnall_registry_state_receipt_v1','new_key':key,'record':record,
    'all_other_records_unchanged':True,'other_record_count':len(records)-1,'full_registry_copied':False,
    'registry_before_sha256':hashlib.sha256(before).hexdigest(),'registry_after_sha256':hashlib.sha256(registry_path.read_bytes()).hexdigest()}
(e/'registry-state-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
asset=e/'pilot-asset-verification.json'
if asset.exists():
    data=json.loads(asset.read_bytes())
    if 'historical_physical_source_commit' in data:
        data['historical_physical_science_tree_oid']=data.pop('historical_physical_source_commit')
        asset.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
paths=[path for path in sorted(e.iterdir()) if path.is_file() and path.name not in ('raw-source-manifest.json','raw-evidence.tar.gz') and path.suffix not in ('.gz','.bundle')]
entries=[(path,path.name) for path in paths]
run=old/'cnall-v2'
if run.exists():
    entries += [(path,'raw/cnall-v2/'+path.relative_to(run).as_posix()) for path in sorted(run.rglob('*')) if path.is_file()]
log=old/'cnall-v2-15895364.log'
if log.exists(): entries.append((log,'raw/cnall-v2-15895364.log'))
manifest={'schema':'cpu_binding_cnall_raw_manifest_v1','job_id':'15895364','state':state,'terminal':terminal,
    'snapshot_utc':record['final_snapshot_utc'],'files':[{'name':name,'remote_source':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path,name in entries]}
(e/'raw-source-manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
with tarfile.open(e/'raw-evidence.tar.gz','w:gz') as stream:
    for path,name in entries: stream.add(path,arcname=name)
    stream.add(e/'raw-source-manifest.json',arcname='raw-source-manifest.json')
print(json.dumps({'state':state,'terminal':terminal,'raw_files':len(entries),'raw_archive_sha256':hashlib.sha256((e/'raw-evidence.tar.gz').read_bytes()).hexdigest(),'raw_run_exists':run.exists(),'paid_sbatch_invocations':1,'remaining':0},sort_keys=True))
PY
cat "$E/sacct-parent.psv"
cat "$E/occupying-jobs-scontrol.txt"
