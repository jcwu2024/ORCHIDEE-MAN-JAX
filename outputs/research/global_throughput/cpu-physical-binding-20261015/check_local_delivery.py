"""Verify recovered target receipt against final local artifacts and links."""
from pathlib import Path
import hashlib, json, re, subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    manifest = json.loads((HERE / 'delivery-manifest.json').read_bytes())
    receipt = json.loads((HERE / 'integrity-verification.json').read_bytes())
    assert receipt['status'] == 'passed'
    assert receipt['delivery_manifest_sha256'] == sha(HERE / 'delivery-manifest.json')
    for item in manifest['files']:
        assert sha(HERE / item['name']) == item['sha256'], item['name']
    raw = json.loads((HERE / 'free-source-manifest.json').read_bytes())
    for item in raw['files']:
        assert sha(HERE / item['name']) == item['sha256'], item['name']
    links = 0
    for snapshot in (HERE / 'document-snapshots').glob('*.md'):
        doc = ROOT / 'docs/research/global_throughput' / snapshot.name
        assert doc.read_bytes() == snapshot.read_bytes()
        for match in re.finditer(r'\]\(([^)]+)\)', doc.read_text(encoding='utf-8')):
            target = match[1]
            if ':' not in target and not target.startswith('#'):
                assert (doc.parent / target.split('#')[0]).exists(), (doc.name, target)
                links += 1
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip() == 'b35d55f2066520157c8133d28494dfb9df171683'
    subprocess.run(['git', 'diff', '--check'], cwd=ROOT, check=True)
    evidence = sorted(set([item['name'] for item in manifest['files']] + [item['name'] for item in raw['files']] +
        ['delivery-manifest.json', 'integrity-verification.json', 'final-delivery-transport.log',
         'sync-delivery.sh', 'prepare_delivery.py', 'check_local_delivery.py']))
    (HERE / 'git-evidence-files.txt').write_text(''.join(str((HERE/name).relative_to(ROOT)).replace('\\', '/')+'\n' for name in evidence), encoding='utf-8', newline='\n')
    print(json.dumps({'status': 'passed', 'delivery_files_local_equal_target_manifest': len(manifest['files']),
        'raw_files_local_equal_source_manifest': len(raw['files']), 'final_document_links_exist': links,
        'research_HEAD_unchanged': True, 'suggested_git_evidence_files': len(evidence)}, indent=2))

if __name__ == '__main__':
    main()
