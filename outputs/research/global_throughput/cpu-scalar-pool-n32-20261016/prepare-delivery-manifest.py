"""Freeze an explicit review/stage list; do not stage, commit, push or submit."""
from pathlib import Path
import hashlib,json,re,subprocess
e=Path(__file__).resolve().parent; root=e.parents[3]
mirror=json.loads((e/'mirror-verification.json').read_bytes())
for item in mirror['files']:
    data=(e/item['relative_path']).read_bytes()
    assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256']
links=[]
for target in re.findall(r'\[[^\]]*\]\(([^\s)]+)\)',(e/'CURRENT_RESULT.md').read_text(encoding='utf-8')):
    assert (e/target).exists(),target
    links.append(target)
doc_dir=root/'docs/research/global_throughput'
main=(doc_dir/'CPU4_N32_PILOT_REVIEW.md').read_text(encoding='utf-8')
prompt=(doc_dir/'NEW_PROJECT_PROMPT.md').read_text(encoding='utf-8')
assert '4435 CPU-s（01:13:55），4435/3371=1.315633 busy cores，4CPU归一32.890834%' in main
assert '本轮未实现' not in prompt and '本次已沿用原GPU有限超差exploratory政策' in prompt
assert mirror['all_local_source_remote_target_bytes_and_sha_match'] and mirror['execution_worktree_clean']
subprocess.run(['git','diff','--check'],cwd=root,check=True)
acceptance={'schema':'cpu_scalar_pool_n32_final_acceptance_v1','remote_mirror_small_files_verified':len(mirror['files']),
    'artifact_index_links_verified':links,'parent_requested_whole_allocation_CPU_utilization_written':True,
    'new_project_prompt_current_GPU_policy_corrected':True,'scientific_acceptance':False,
    'normal_commit_or_push_performed':False,'new_jobs_submitted_after_15897520':0,
    'source_metadata_verification':'delivery-verification.json','remote_mirror_verification':'mirror-verification.json'}
(e/'final-acceptance.json').write_text(json.dumps(acceptance,indent=2,sort_keys=True)+'\n',encoding='utf-8')
doc_names=['CPU4_N32_PILOT_REVIEW.md','CPU_PHYSICAL_BINDING_DIAGNOSTIC.md','README.md','SERVER_BENCHMARK.md','SUPERVISOR_HANDOFF.md','NEW_PROJECT_PROMPT.md']
paths=[root/'.gitattributes',*[doc_dir/name for name in doc_names]]
excluded=[path for path in e.rglob('*') if path.is_file() and (path.name.endswith(('.tar.gz','.bundle')) or path.name=='monitor-005.log')]
manifest_path=e/'delivery-stage-manifest.json'; list_path=e/'delivery-stage-files.txt'
paths += [path for path in e.rglob('*') if path.is_file() and path not in excluded and path not in [manifest_path,list_path]]
stage_paths=sorted(set(paths+[manifest_path,list_path]),key=lambda p:p.relative_to(root).as_posix())
list_path.write_text(''.join(path.relative_to(root).as_posix()+'\n' for path in stage_paths),encoding='utf-8')
entries=[]
for path in stage_paths:
    if path==manifest_path:continue
    data=path.read_bytes(); entries.append({'path':path.relative_to(root).as_posix(),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
manifest={'schema':'cpu_scalar_pool_n32_explicit_stage_manifest_v1','stage_file_count':len(stage_paths),
    'total_hashed_bytes':sum(item['bytes'] for item in entries),'files':entries,
    'self_hash_omitted_to_avoid_recursion':manifest_path.relative_to(root).as_posix(),
    'excluded_existing_files':[path.relative_to(root).as_posix() for path in excluded],
    'exclusion_reason':'transport archives stay local/remote; oversized intermediate monitor005 duplicates final captured metadata',
    'no_scientific_binary_arrays_in_stage_list':all(path.suffix!='.pkl' for path in stage_paths),
    'normal_commit_or_push_performed':False,'parent_owns_final_acceptance_staging_commit_and_bundle':True}
manifest_path.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf-8')
print(json.dumps({k:manifest[k] for k in ['stage_file_count','total_hashed_bytes','excluded_existing_files','no_scientific_binary_arrays_in_stage_list']},indent=2))
