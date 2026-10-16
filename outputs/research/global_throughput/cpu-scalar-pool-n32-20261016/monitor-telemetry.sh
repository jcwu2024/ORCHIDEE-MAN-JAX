#!/bin/bash
set -euo pipefail
P=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
S=/rmprog/slurm/v22.05.7/bin
date -u +%FT%TZ
"$S/sacct" -j 15897520 -n -P -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,NodeList,TotalCPU
"$P/.venvs/orcjax_cpu/bin/python" -B - "$P" <<'PY'
from pathlib import Path
import json,sys
r=Path(sys.argv[1])/'runtime/outputs/research/global_throughput/server-benchmark/cpu4-15897520/pool4'
def compact_compilations(data):
    return {name:{k:value.get(k) for k in ['stablehlo_sha256','cache_events','compiled_input_signature','lowered_input_signature']} for name,value in data.items()}
for path in [r/'report.json',*sorted((r/'workers').glob('*/report.json'))]:
    if not path.exists(): continue
    data=json.loads(path.read_bytes())
    print(json.dumps({'file':str(path.relative_to(r)),'status':data.get('status'),'message':data.get('message'),
        'timing':data.get('timing'),'compilations':compact_compilations(data.get('compilations',{})),
        'ready_workers':[{**{k:w.get(k) for k in ['cpu','startup_wall_seconds','startup_CPU_user_system_seconds','observed_persistent_cache_hits','timing']},'compilations':compact_compilations(w.get('compilations',{}))} for w in data.get('pool_workers',[])],
        'sampled_peak_RSS':data.get('pool_resource_policy',{}).get('peak_observed_summed_RSS_bytes'),
        'gate_count':len(data.get('gates',[])),
        'gate_groups':{label:{'count':len(values),'passed':sum(v.get('passed') is True for v in values),'failed':sum(v.get('passed') is False for v in values)} for label,values in [(part,[g for g in data.get('gates',[]) if part in g.get('name','')]) for part in ['GPU_reference','cross_mode_server_scalar','frozen_reset_repeat']]},
        'last_events':[json.loads(line) for line in (path.parent/'events.jsonl').read_text().splitlines()[-3:]] if (path.parent/'events.jsonl').exists() else []},sort_keys=True))
PY
