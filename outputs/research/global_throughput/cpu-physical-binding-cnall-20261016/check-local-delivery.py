"""Accept the recovered small-file target receipt and final document links."""
from pathlib import Path
import hashlib,json,re,subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    manifest=json.loads((HERE/'delivery-manifest.json').read_bytes())
    receipt=json.loads((HERE/'integrity-verification.json').read_bytes())
    assert receipt['status']=='passed' and receipt['delivery_manifest_sha256']==sha(HERE/'delivery-manifest.json')
    for item in manifest['files']:
        assert sha(HERE/item['name'])==item['sha256'],item['name']
    raw=json.loads((HERE/'raw-source-manifest.json').read_bytes())
    for item in raw['files']: assert sha(HERE/item['name'])==item['sha256'],item['name']
    links=0
    for snapshot in (HERE/'document-snapshots').glob('*.md'):
        doc=ROOT/'docs/research/global_throughput'/snapshot.name
        assert doc.read_bytes()==snapshot.read_bytes()
        for match in re.finditer(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
            target=match[1]
            if ':' in target or target.startswith('#'): continue
            assert (doc.parent/target.split('#')[0]).exists(),(doc.name,target); links+=1
    subprocess.run(['git','diff','--check'],cwd=ROOT,check=True)
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()
    assert head=='1fb20fb793357ebbd4cfe6813523057459d43572'
    names=sorted(set([item['name'] for item in manifest['files']]+['delivery-manifest.json','integrity-verification.json','delivery-job-scontrol.txt','final-delivery-transport.log','check-local-delivery.py']))
    (HERE/'git-evidence-files.txt').write_text(''.join((HERE/name).relative_to(ROOT).as_posix()+'\n' for name in names),encoding='utf-8',newline='\n')
    print(json.dumps({'status':'passed','local_files_match_target_manifest':len(manifest['files']),
        'raw_files_verified':len(raw['files']),'final_document_links':links,'research_HEAD_unchanged':True,
        'suggested_git_evidence_files':len(names),'latest_job_state':receipt['job_current_state'],'latest_job_state_utc':receipt['utc']},indent=2))

if __name__=='__main__': main()
