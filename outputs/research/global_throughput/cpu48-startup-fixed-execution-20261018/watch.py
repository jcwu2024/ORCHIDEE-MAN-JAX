"""Live read-only metadata snapshots of the sole job; no scheduler mutation."""
import json
import time
from remote_ops import OUT, remote

SCRIPT=r'''set -u
date -u +%FT%TZ
/rmprog/slurm/v22.05.7/bin/squeue -j 15941055 -h -o '%i|%T|%R|%M|%D|%C' || true
/rmprog/slurm/v22.05.7/bin/sacct -X -j 15941055 -n -P -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS || true
/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/.venvs/orcjax_cpu/bin/python -B - <<'PY'
import json
from pathlib import Path
r=Path('/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/server-benchmark/cpu48-independent-15941055')
s={'admissions':len(list(r.glob('admission-[0-9]*.json'))),'ready_ranks':len(list(r.glob('ready-[0-9]*.json'))),'rank_terminals':len(list(r.glob('terminal-[0-9]*.json'))),'admission_release':(r/'admission-release.json').exists(),'ready_release':(r/'ready-release.json').exists(),'parent_terminal':(r/'terminal.json').exists(),'failures':{p.name:json.loads(p.read_text()) for p in r.glob('failure-*.json')},'ranks':{},'worker_phases':{}}
for p in sorted(r.glob('rank-*/report.json')):
 try:
  v=json.loads(p.read_text());s['ranks'][p.parent.name]={'status':v.get('status'),'ready_workers':len(v.get('pool_workers',[])),'rounds':len(v.get('rounds',[])),'gates':len(v.get('gates',[])),'message':v.get('message'),'last_phase':v.get('phases',[])[-1:]}
 except Exception as e:s['ranks'][p.parent.name]={'read_exception':str(e)}
for p in sorted(r.glob('rank-*/workers/cpu*/report.json')):
 try:
  v=json.loads(p.read_text());phases=v.get('phases',[]);name=phases[-1]['phase'] if phases else 'no_phase';s['worker_phases'][name]=s['worker_phases'].get(name,0)+1
 except Exception as e:s['worker_phases']['read_exception']=str(e)
print(json.dumps(s,sort_keys=True))
PY
'''
previous=None
start=1+max([int(p.stem.split('-')[1]) for p in OUT.glob('watch-[0-9]*.txt')],default=0)
for number in range(start,95):
    try:
        stdout,stderr,code=remote(SCRIPT,f'watch-{number:03d}',check=False)
    except Exception as exc:
        print('WATCH TRANSPORT STOP: '+str(exc)+'; read-only reconciliation only',flush=True)
        raise
    lines=stdout.splitlines()
    if code:
        print('WATCH NONZERO STOP; inspect saved snapshot',flush=True)
        raise SystemExit(code)
    states=[x for x in lines if x.startswith('15941055|')]
    data=json.loads(lines[-1])
    signature=json.dumps(data,sort_keys=True)
    print(lines[0]+' '+'; '.join(states),flush=True)
    if signature!=previous:
        print(signature,flush=True);previous=signature
    accounting=[s.split('|')[1] for s in states if len(s.split('|'))==5]
    if accounting and accounting[-1] not in ('PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED'):
        print('TERMINAL OBSERVED; collect authoritative all-row accounting',flush=True)
        break
    time.sleep(60)
else:
    print('Bounded live watch exhausted; reconcile read-only, no new submit',flush=True)
