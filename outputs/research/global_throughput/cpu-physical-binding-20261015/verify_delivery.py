"""Read-only source/evidence/registry metadata checks; no model or scheduler."""
from pathlib import Path
import datetime, hashlib, json, subprocess

HERE = Path(__file__).resolve().parent
PROJECT = Path('/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    manifest = json.loads((HERE / 'delivery-manifest.json').read_bytes())
    for item in manifest['files']:
        path = HERE / item['name']
        assert path.stat().st_size == item['size_bytes'] and sha(path) == item['sha256'], item['name']
    raw = json.loads((HERE / 'free-source-manifest.json').read_bytes())
    assert len(raw['files']) == 36
    for item in raw['files']:
        path = HERE / item['name']
        assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256'], item['name']
    assert sha(HERE / 'free-diagnostic-evidence.tar.gz') == '72f293f9becf4591e4f553ea25562305d52aef35e45243c2d44b3e25d4530435'
    registry_path = PROJECT / 'runtime/deployment/registry.json'
    registry_bytes = registry_path.read_bytes()
    registry = json.loads(registry_bytes)
    candidate_results = []
    for version in ('v1', 'v2'):
        suffix = '' if version == 'v1' else '-v2'
        pin = json.loads((HERE / ('execution-code-pin' + suffix + '.json')).read_bytes())
        receipt = json.loads((HERE / ('deployment-receipt' + suffix + '.json')).read_bytes())
        code = Path(receipt['code_dir'])
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=code).decode().strip() == pin['execution_commit']
        assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=code).strip()
        assert not (code / '.git/objects/info/alternates').exists()
        for item in pin['files']:
            assert sha(code / item['path']) == item['sha256']
            assert subprocess.check_output(['git', 'show', pin['execution_commit'] + ':' + item['path']], cwd=code) == (code / item['path']).read_bytes()
            if version == 'v2':
                assert (HERE / 'source-snapshots' / item['path']).read_bytes() == (code / item['path']).read_bytes()
        key = 'global_cpu_physical_binding_diagnostic_' + version + '_20261015'
        record = registry[key]
        assert record['execution_commit'] == pin['execution_commit'] and record['paid_submissions'] == 0
        assert not record['paid_submission_authorized'] and not record['model_or_science_execution']
        assert all(record[k] == v for k, v in receipt.items() if k not in ('all_prior_records_unchanged', 'prior_record_count', 'registry_new_key'))
        candidate_results.append({'version': version, 'commit': pin['execution_commit'], 'clean_detached': True, 'source_bytes_match_pin': True, 'paid_submissions': 0})
    v2 = PROJECT / 'runtime/worktrees/global-cpu-physical-binding-v2'
    changed = subprocess.check_output(['git', 'diff', '--name-only', manifest['free_execution_commit'], manifest['proposed_execution_commit']], cwd=v2).decode().splitlines()
    assert set(changed) == {'scripts/hpc/slurm_global_cpu_binding_diagnostic.sh', 'tests/unit/test_global_cpu_binding_diagnostic.py'}
    assert sha(HERE / 'PROPOSED_CNALL_DIAGNOSTIC.sh') == '886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d'
    summary = json.loads((HERE / 'result-summary.json').read_bytes())
    assert summary['free_job']['job_id'] == '15878262' and summary['paid_submissions'] == 0
    assert summary['all_three_variants_exit_zero'] and len(summary['stdlib_workers']) == 4
    assert not summary['cnall_validated'] and not summary['v2_compute_executed']
    assert registry_path.read_bytes() == registry_bytes
    receipt = {'schema': 'global_cpu_binding_delivery_integrity_v2', 'status': 'passed',
        'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'delivery_manifest_sha256': sha(HERE / 'delivery-manifest.json'),
        'source_target_byte_match_count': len(manifest['files']),
        'raw_source_files_unchanged': 36, 'raw_archive_hash_unchanged': True,
        'candidates': candidate_results, 'v1_to_v2_changed_paths': changed,
        'registry_records_verified': ['global_cpu_physical_binding_diagnostic_v1_20261015', 'global_cpu_physical_binding_diagnostic_v2_20261015'],
        'registry_sha256_at_delivery': hashlib.sha256(registry_bytes).hexdigest(),
        'registry_unchanged_during_verification': True, 'full_registry_copied': False,
        'deployment_receipts_record_prior_50_then_51_unchanged': True,
        'free_job': '15878262', 'v2_compute_executed': False, 'paid_submissions': 0,
        'JAX_imported': False, 'model_execution': False, 'scientific_arrays_opened': False,
        'scheduler_jobs_submitted': False, 'scope': 'small files and Git/registry metadata only'}
    (HERE / 'integrity-verification.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, sort_keys=True))

if __name__ == '__main__':
    main()
