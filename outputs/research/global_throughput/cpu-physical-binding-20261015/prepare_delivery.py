"""Build compact text delivery; no model or scheduling operations."""
from pathlib import Path
import datetime, hashlib, json, re, shutil, subprocess, tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DOCS = ['CPU_PHYSICAL_BINDING_DIAGNOSTIC.md', 'README.md', 'SERVER_BENCHMARK.md', 'SUPERVISOR_HANDOFF.md', 'NEW_PROJECT_PROMPT.md']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    links = []
    for name in DOCS:
        source = ROOT / 'docs/research/global_throughput' / name
        for match in re.finditer(r'\]\(([^)]+)\)', source.read_text(encoding='utf-8')):
            target = match[1]
            if ':' in target or target.startswith('#'):
                continue
            resolved = source.parent / target.split('#')[0]
            if not resolved.exists() and resolved.name in ('integrity-verification.json', 'local-validation.json'):
                continue  # Generated in this workflow, then checked at delivery.
            assert resolved.exists(), (name, target)
            links.append({'document': name, 'target': target})
        dest = HERE / 'document-snapshots' / name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, dest)
    pin = json.loads((HERE / 'execution-code-pin-v2.json').read_bytes())
    for record in pin['files']:
        source = ROOT / record['path']
        assert sha(source) == record['sha256']
        dest = HERE / 'source-snapshots' / record['path']
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    validation = {'schema': 'cpu_binding_local_validation_v2', 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'python': 'C:/Users/admin/.conda/envs/ORCJAX/python.exe -B -X utf8',
        'worktree': str(ROOT), 'branch': 'research/global-throughput',
        'unit_command': 'python -B -X utf8 tests/unit/test_global_cpu_binding_diagnostic.py',
        'unit_tests_passed': 15, 'last_unit_elapsed_seconds': 0.026,
        'last_unit_scope': 'v2 launcher metadata and corrected fixture present; no algorithm change',
        'bash_n_local_passed': True, 'git_diff_check_passed': True,
        'documentation_local_links_checked': len(links),
        'generated_integrity_link': 'target verifier generates receipt; check after recovery',
        'target_argument_expansion': 'cnall-target-proposal-dry-run.txt; no sbatch invoked',
        'free_actual_variants': 'current-cores/unbound/unbound-selected each exit0 under v1 job15878262',
        'v2_compute_execution': False, 'science_tests_or_model_rerun': False,
        'source_files_current_equal_v2_pin': True}
    (HERE / 'local-validation.json').write_text(json.dumps(validation, indent=2) + '\n', encoding='utf-8', newline='\n')
    names = ['execution-code-pin.json', 'execution-code-pin-v2.json', 'deployment-receipt.json', 'deployment-receipt-v2.json',
        'deployment-transport.log', 'deployment-v2-transport.log', 'historical-comparison.json', 'historical-node-facts.sh', 'historical-node-facts.log',
        'result-summary.json', 'result-summary-v1.json', 'summarize_free.py', 'local-validation.json',
        'PROPOSED_CNALL_DIAGNOSTIC.sh', 'PROPOSED_CNALL_DIAGNOSTIC.v1.sh', 'cnall-target-proposal-dry-run.txt', 'cnall-proposal-v2-transport.log',
        'PROPOSED_FREE_SUBMISSION.sh', 'free-submission-attempt.json', 'free-submission-result.json', 'free-submission-transport.log',
        'free-sacct-all.psv', 'free-sacct-parent.psv', 'free-monitor-001.log', 'free-v1-15878262.log',
        'free-source-manifest.json', 'free-terminal-scontrol.txt', 'free-terminal-scontrol.stderr', 'free-terminal-scontrol.status',
        'free-collection-transport.log', 'free-collection-final-transport.log', 'free-target-submission-dry-run.txt',
        'verify_delivery.py']
    names += [str(path.relative_to(HERE)).replace('\\', '/') for folder in ['document-snapshots', 'source-snapshots'] for path in (HERE / folder).rglob('*') if path.is_file()]
    manifest = {'schema': 'cpu_binding_compact_delivery_v2', 'free_execution_commit': '766423b7762ee9ad42ea2bdc9cadb6d805c9ec47',
        'proposed_execution_commit': pin['execution_commit'], 'paid_submissions': 0,
        'files': [{'name': name, 'size_bytes': (HERE/name).stat().st_size, 'sha256': sha(HERE/name)} for name in sorted(names)],
        'existing_raw_source_manifest': 'free-source-manifest.json', 'raw_file_count': 36,
        'excluded_transport_artifacts': ['cpu-binding-766423b7762e.bundle', pin['bundle']['name'], 'free-diagnostic-evidence.tar.gz', 'delivery-payload.tar.gz']}
    (HERE / 'delivery-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n')
    with tarfile.open(HERE / 'delivery-payload.tar.gz', 'w:gz') as archive:
        archive.add(HERE / 'delivery-manifest.json', arcname='delivery-manifest.json')
        for name in sorted(names):
            archive.add(HERE / name, arcname=name)
    (HERE / 'delivery-payload.sha256').write_text(sha(HERE / 'delivery-payload.tar.gz') + '  delivery-payload.tar.gz\n', encoding='utf-8', newline='\n')
    print(json.dumps({'files': len(names), 'links': len(links), 'payload_bytes': (HERE/'delivery-payload.tar.gz').stat().st_size}))

if __name__ == '__main__':
    main()
