"""Focused artifact acceptance: captured metadata, derived quantities and current links."""
from pathlib import Path
import ast,hashlib,json,math,re,statistics,subprocess
e=Path(__file__).resolve().parent; root=e.parents[3]
load=lambda path:json.loads(path.read_bytes())
counts={}
for name in ['diagnostic-source-manifest.json','model-source-manifest.json']:
    m=load(e/name)
    for item in m['files']:
        data=(e/item['name']).read_bytes()
        assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],item
    counts[name]=len(m['files'])
a=load(e/'model-result.json'); t=a['terminal']; account=a['accounting']
assert t['scheduler_state']=='COMPLETED' and t['ExitCode']=='0:0' and t['ElapsedRaw']==3371 and t['AllocCPUS']==4
assert t['execution_worktree_clean'] and t['execution_commit']=='bae03d9ef78726f00987737cdc58eac705a922ae'
assert a['all_required_stages_complete'] and a['measurement_status']=='complete' and a['scientific_acceptance'] is False
assert a['admission_passed'] and len(a['workers'])==4 and all(w['ready'] and w['scalar_compile_count']==1 for w in a['workers'])
assert sorted(i for w in a['workers'] for i in w['assigned_point_indices'])==list(range(64))
for key in ['CPU_internal_strict','frozen_reset']:
    assert a[key]['count']==1 and a[key]['passed']==1 and a[key]['failed']==0 and a[key]['compared_leaves']==[760]
gpu=a['GPU_reference_gates']; assert gpu['count']==64 and gpu['passed']==61 and gpu['failed']==3
for gate in gpu['gates']:
    if not gate['passed']: assert gate['exploratory_continuation'] and all(f['reason']=='tolerance' for f in gate['failures'])
assert a['first_wrapper_seconds'] is None and a['first_core_seconds']==35.33238298818469
for key in ['warm_core','warm_wrapper']:
    metric=a[key]; values=metric['samples_seconds']; assert len(values)==5 and len(metric['process_CPU_samples'])==5
    assert metric['median_seconds']==statistics.median(values) and metric['min_seconds']==min(values) and metric['max_seconds']==max(values)
    assert metric['valid_point_days']==896 and metric['point_days_per_second']==896/metric['median_seconds']
    for sample in metric['process_CPU_samples']:
        assert len(sample['worker_samples'])==4
        assert sorted(i for w in sample['worker_samples'] for i in w['completed_point_indices'])==list(range(64))
    for rate in [.05,.07]:
        assert math.isclose(metric[f'CNY_per_point_day_at_{str(rate).replace(".","_")}'],4*metric['median_seconds']/3600*rate/896)
assert account['allocated_core_hours']==4*3371/3600 and account['full_parent_counted_once'] and not account['diagnostic_parent_combined']
assert not list((e/'model-15897520').rglob('*.pkl'))
for path in e.glob('*.py'): ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
doc_names=['CPU4_N32_PILOT_REVIEW.md','CPU_PHYSICAL_BINDING_DIAGNOSTIC.md','README.md','SERVER_BENCHMARK.md','SUPERVISOR_HANDOFF.md','NEW_PROJECT_PROMPT.md']
links=0
for name in doc_names:
    path=root/'docs/research/global_throughput'/name; text=path.read_text(encoding='utf-8')
    for value in re.findall(r'\[[^\]]*\]\(([^\s)]+)\)',text):
        if '://' in value or value.startswith('#'):continue
        target=(path.parent/value.split('#')[0]).resolve()
        assert target.exists(),(name,value,target)
        links+=1
    assert '仍PENDING' not in text and '仍pending' not in text and '尚未批准/提交模型pilot' not in text
changed=subprocess.check_output(['git','diff','--name-only'],cwd=root).decode().splitlines()
allowed={'.gitattributes',*[str(Path('docs/research/global_throughput')/name).replace('\\','/') for name in doc_names]}
assert set(changed)<=allowed,changed
subprocess.run(['git','diff','--check'],cwd=root,check=True)
receipt={'schema':'cpu_scalar_pool_n32_delivery_verification_v1','source_metadata_files_verified':counts,
    'model_arrays_downloaded':False,'five_complete_core_and_wrapper_samples_verified':True,
    'all_64_unique_assignments_and_each_sample_completions_verified':True,'CPU_strict_and_reset_760_pass_separately_verified':True,
    'GPU_61_of_64_with_only_finite_tolerance_failures_verified':True,'scientific_acceptance':False,
    'first_wrapper_missing_preserved':True,'full_parent_cost_once_diagnostic_separate':True,
    'current_document_links_verified':links,'changed_tracked_paths':changed,'production_code_changes':False,
    'tests_rerun':'none: artifact/docs-only; reused completed14startup/18launcher/81interface and reference-load15866448',
    'git_diff_check':'passed','normal_commit_or_push_performed':False}
(e/'delivery-verification.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n',encoding='utf-8')
print(json.dumps(receipt,indent=2,sort_keys=True))
