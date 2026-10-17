"""Bounded saved-metadata/docs/syntax verification; no model execution."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
analysis=json.loads((OUT/'terminal-analysis.json').read_text(encoding='utf-8'))
ledger=json.loads((OUT/'authorization-ledger.json').read_text(encoding='utf-8'))
assert ledger['state']=='closed_terminal_completed' and ledger['submission_count']==1 and ledger['remaining']==0
assert analysis['measurement_complete'] and analysis['cleanup_success_certified_by_all_rank_and_parent_terminals']
assert analysis['failed_gates_finite_GPU_tolerance_only'] and analysis['not_reached']==[]
assert analysis['cache_summary']['scalar_compile_count_sum']==48
assert analysis['cache_summary']['persistent_MISS_events']==48 and analysis['cache_summary']['observed_persistent_hit_events']==0
assert analysis['terminal_status']=='COMPLETED' and analysis['exit_code']=='0:0' and not analysis['scientific_acceptance']
raw=OUT/'terminal-15941055/protocol'
final=[w for p in raw.glob('rank-*/report.json') for w in json.loads(p.read_text())['worker_final_metadata']]
assert len(final)==48 and len({w['pid'] for w in final})==48
assert all(sum('PERSISTENT COMPILATION CACHE MISS' in e['message'] for e in w['cache_events'])==1 and not w['observed_persistent_cache_hits'] for w in final)
for name,expected in [('PROPOSED_CPU48_STARTUP_FIXED.sh','c008067c04ba6152db4e6050482cc78db5d32854585f9be56c6718a302fab8e3'),('scalar-admission.json','d7a831105bc2c4df6333014cb64535c463626fc50e9b689b8c7d5a0e70429c1a')]:
    assert hashlib.sha256((OUT.parent/'cpu48-startup-fix-20261017'/name).read_bytes()).hexdigest()==expected
before=json.loads((OUT/'registry-before.json').read_text());after=json.loads((OUT/'registry-current.json').read_text())
assert set(after)==set(before)|{'global_cpu48_startup_fixed_single_20261018'}
assert all(after[k]==v for k,v in before.items())
scripts=list(OUT.glob('*.py'))
for path in scripts:ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
for name in ('submit-once.sh','collect-terminal.sh'):
    subprocess.run(['C:/Program Files/Git/bin/bash.exe','-n',str(OUT/name)],check=True)
doc=ROOT/'docs/research/global_throughput/CPU48_STARTUP_FIXED_EXECUTION.md'
links=[]
for target in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
    if '://' in target or target.startswith('#'):continue
    path=(doc.parent/unquote(target.split('#')[0])).resolve()
    assert path.exists(),str(path)
    links.append(str(path.relative_to(ROOT)))
record={'schema':'cpu48-startup-fixed-execution-delivery-verification-v1','status':'PASS',
 'saved_metadata_gate_cleanup_cache_ledger_registry_checks':'PASS','frozen_proposal_admission_bytes':'unchanged',
 'python_scripts_AST':len(scripts),'new_submission_collection_shell_syntax':'PASS','result_doc_links_verified':len(links),
 'JAX_model_GPU_reference_or_accepted_mechanism_reruns':False,'scientific_arrays_downloaded_or_bulk_rehashed':False,
 'source_code_changed':False,'job_id':'15941055','submission_count':1,'remaining':0}
(OUT/'verification.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n',encoding='utf-8')
print(json.dumps(record,indent=2))
