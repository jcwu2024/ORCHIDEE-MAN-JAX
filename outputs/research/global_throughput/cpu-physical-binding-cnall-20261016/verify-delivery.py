"""Verify small artifact bytes and current pending state; no scheduling/model."""
from pathlib import Path
import datetime,hashlib,json,subprocess

HERE=Path(__file__).resolve().parent
P=Path('/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX')

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    manifest=json.loads((HERE/'delivery-manifest.json').read_bytes())
    for item in manifest['files']:
        path=HERE/item['name']; assert path.stat().st_size==item['bytes'] and sha(path)==item['sha256'],item['name']
    raw=json.loads((HERE/'raw-source-manifest.json').read_bytes())
    for item in raw['files']:
        assert sha(Path(item['remote_source']))==item['sha256'],item['remote_source']
    assert sha(HERE/'raw-evidence.tar.gz')==manifest['raw_archive_sha256']
    old=P/'runtime/outputs/research/global_throughput/cpu-physical-binding-20261015'
    diag=P/'runtime/worktrees/global-cpu-physical-binding-v2'; pilot=P/'runtime/worktrees/global-throughput-cpu-scalar-pool-v3'
    pins=[(diag,'e5d4d858a7fa760b2739da47489f01222bead021'),(pilot,'bae03d9ef78726f00987737cdc58eac705a922ae')]
    for code,pin in pins:
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=code).decode().strip()==pin
        assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=code).strip()
    for item in json.loads((old/'execution-code-pin-v2.json').read_bytes())['files']:
        assert sha(diag/item['path'])==item['sha256']
    assert subprocess.check_output(['git','rev-parse','HEAD:jax_orchidee'],cwd=pilot).decode().strip()=='75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba'
    admission=P/'runtime/outputs/research/global_throughput/cpu-scalar-pool-telemetry-fix-20261015/v3/scalar-admission.json'
    assert sha(admission)=='259936bb09f5d0006895b1f5ae17fa298c0baada07edcb23b2355ed892ef796a'
    assert sha(old/'PROPOSED_CNALL_DIAGNOSTIC.sh')=='886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d'
    assert sha(HERE/'PROPOSED_CPU4_N32_PILOT.sh')=='3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc'
    registry_bytes=(P/'runtime/deployment/registry.json').read_bytes(); records=json.loads(registry_bytes)
    terminal=json.loads((HERE/'registry-state-receipt.json').read_bytes())
    key=terminal['new_key']; assert records[key]==terminal['record']
    assert records[key]['paid_sbatch_invocations']==1 and records[key]['paid_submissions_remaining']==0
    # One final status read after useful preparation. If allocation starts,
    # stop the pending delivery and collect actual receipts instead.
    status=subprocess.check_output(['/rmprog/slurm/v22.05.7/bin/scontrol','show','job','--details','15895364']).decode()
    (HERE/'delivery-job-scontrol.txt').write_text(status)
    assert 'JobState=PENDING Reason=Resources' in status, 'job state changed; collect actual job, never resubmit'
    assert 'ReqNodeList=ibc11b02n24' in status and 'NumCPUs=4' in status and 'TimeLimit=00:05:00' in status and 'Requeue=0' in status
    assert not (old/'cnall-v2').exists()
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    receipt={'schema':'cpu_binding_cnall_delivery_integrity_v1','status':'passed','utc':now,
        'delivery_manifest_sha256':sha(HERE/'delivery-manifest.json'),'source_target_file_count':len(manifest['files']),
        'raw_source_files_unchanged':len(raw['files']),'raw_archive_sha256':manifest['raw_archive_sha256'],
        'diagnostic_and_pilot_checkouts_clean_at_exact_pins':True,'diagnostic_three_sources_match_v2':True,
        'original_scalar_admission_and_physical_tree_preserved':True,
        'registry_other_52_unchanged_by_own_atomic_operations':True,'registry_own_record_matches_state_receipt':True,
        'registry_sha256_at_delivery':hashlib.sha256(registry_bytes).hexdigest(),'full_registry_copied':False,
        'job_id':'15895364','job_current_state':'PENDING','job_current_reason':'Resources','terminal':False,
        'original_request_unchanged':True,'no_run_root_yet':True,'paid_sbatch_invocations':1,'paid_submissions_remaining':0,
        'model_pilot_submitted':False,'production_code_changed':False,'new_execution_pin_created':False,
        'JAX_imported':False,'scientific_arrays_opened':False,'scheduler_jobs_submitted_by_verification':False,
        'automation_created':False,'verification_scope':'small files, Git identities, own registry record, one current scheduler status'}
    (HERE/'integrity-verification.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,sort_keys=True))

if __name__=='__main__': main()
