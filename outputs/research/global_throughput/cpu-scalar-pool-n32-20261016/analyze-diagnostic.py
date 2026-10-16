"""Compare captured same-job cpusets, sysfs and whole-system hwloc IDs."""
from pathlib import Path
import json,re
e=Path(__file__).resolve().parent; r=e/'diagnostic-15895364'
batch=json.loads((r/'batch.json').read_bytes())
topology={item['logical_cpu']:item for item in batch['topology']}
task=batch['task_affinity']; selected=[topology[cpu] for cpu in task]
text=(r/'parent-job-scontrol.txt').read_text(); abstract=re.search(r'CPU_IDs=([^\s]+)',text)[1]
ids=[]
for token in abstract.split(','):
    if '-' in token:
        first,last=map(int,token.split('-')); ids.extend(range(first,last+1))
    else: ids.append(int(token))
hwloc={int(a):int(b) for a,b in re.findall(r'PU L#(\d+) \(P#(\d+)\)',(r/'hwloc-whole-system-console.txt').read_text())}
assert (r/'hwloc-whole-system-console.status').read_text().strip()=='0'
mapped=[{'abstract_Slurm_CPU_ID':number,'whole_system_hwloc_PU_L':number,'whole_system_hwloc_PU_P':hwloc[number]} for number in ids]
allocation=batch['cgroup']['allocation']['effective_cpus_from_hierarchy']
assert sorted(item['whole_system_hwloc_PU_P'] for item in mapped)==allocation
assert len(hwloc)==112 and len(set((item['package_id'],item['physical_core_id']) for item in selected))==3
result={'schema':'cpu_binding_n24_causal_evidence_v1','job_id':'15895364',
    'proved':['same-job allocation cpuset itself has3 unique sysfs package/core keys under a4billableCPU request',
        'all steps and cores/none task masks inherit the same4logical/3physical CPUs; task unbinding cannot recover a fourth core',
        'selector blocked before affinity change because exact4 allocation proof fails',
        'full hwloc view has112PUs; applying captured abstract CPU_IDs as its PU L# gives exactly the current allocation Linux CPUs'],
    'allocation_cpuset_path':batch['cgroup']['allocation']['path'],'allocation_cpus':allocation,
    'abstract_CPU_IDs':abstract,'whole_system_hwloc_mapping':mapped,'captured_sysfs_records':selected,
    'physical_keys':batch['allocation_physical_keys'],
    'lscpu_label_note':'lscpu CORE and hwloc L# are normalized indices; sysfs core_id may be sparse. Compare membership/equality, do not substitute numeric labels across tables.',
    'underlying_configuration_hypothesis':'Slurm CPU numbering interpreted as PU indices on an SMT-visible OS while scheduler advertises56/TPC1 is consistent with the exact mapping. Internal Slurm/plugin mechanism is not independently instrumented.',
    'scope':'this node/job; no universal cnall statement or mapping proof for original15869035',
    'production_consequence':'do not adopt none or weaken admission; use independently reviewed historical-success node while retaining actual exact4 gate',
    'new_jobs_submitted_by_analysis':0,'model_execution':False}
(e/'diagnostic-causal-analysis.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
print(json.dumps({'mapping':mapped,'sysfs':selected,'physical_keys':result['physical_keys']},indent=2))
