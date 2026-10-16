"""Build compact pending-job delivery; archives remain transport-only."""
from pathlib import Path
import datetime,hashlib,json,re,shutil,subprocess,tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
DOCS=['CPU_PHYSICAL_BINDING_DIAGNOSTIC.md','CPU4_N32_PILOT_REVIEW.md','README.md','SERVER_BENCHMARK.md','SUPERVISOR_HANDOFF.md','NEW_PROJECT_PROMPT.md']

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    links=0
    for name in DOCS:
        source=ROOT/'docs/research/global_throughput'/name
        for match in re.finditer(r'\]\(([^)]+)\)',source.read_text(encoding='utf-8')):
            target=match[1]
            if ':' in target or target.startswith('#'): continue
            path=source.parent/target.split('#')[0]
            if path.name=='integrity-verification.json' and not path.exists(): continue
            assert path.exists(),(name,target); links+=1
        dest=HERE/'document-snapshots'/name; dest.parent.mkdir(exist_ok=True); shutil.copyfile(source,dest)
    subprocess.run(['git','diff','--check'],cwd=ROOT,check=True)
    validation={'schema':'cpu_binding_cnall_local_validation_v1','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'production_code_changed':False,'new_test_suite_run':False,
        'reused_evidence':'v2 diagnostic15tests; unchanged model14startup/18launcher/81interfaces; free reference load15866448',
        'meaningful_new_checks':['targetBash syntax and actual argument expansion of placement-only wrapper; no sbatch/model','source/pin/clean and original admission checksum','read-only node/queue/partition and privacy configuration','git diff --check and document local links'],
        'document_links_checked_before_generated_integrity':links,'git_diff_check_passed':True,
        'reference_arrays_opened':False,'JAX_imported':False,'model_pilot_submitted':False,
        'pilot_wrapper_diff':'comments and --nodelist only; code/admission/science unchanged'}
    (HERE/'local-validation.json').write_text(json.dumps(validation,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
    excluded={'delivery-manifest.json','integrity-verification.json','delivery-job-scontrol.txt','git-evidence-files.txt','final-delivery-transport.log'}
    names=[p.name for p in HERE.iterdir() if p.is_file() and p.name not in excluded and p.suffix not in ('.gz','.bundle','.sha256')]
    names += ['document-snapshots/'+name for name in DOCS]
    manifest={'schema':'cpu_binding_cnall_compact_delivery_v1','job_id':'15895364','state':'PENDING','terminal':False,
        'files':[{'name':name,'bytes':(HERE/name).stat().st_size,'sha256':sha(HERE/name)} for name in sorted(names)],
        'raw_archive_sha256':sha(HERE/'raw-evidence.tar.gz'),'raw_source_manifest_sha256':sha(HERE/'raw-source-manifest.json'),
        'exclude_from_git':['raw-evidence.tar.gz','delivery-payload.tar.gz','delivery-payload.sha256','*.bundle']}
    (HERE/'delivery-manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
    with tarfile.open(HERE/'delivery-payload.tar.gz','w:gz') as stream:
        stream.add(HERE/'delivery-manifest.json',arcname='delivery-manifest.json')
        for name in sorted(names): stream.add(HERE/name,arcname=name)
    (HERE/'delivery-payload.sha256').write_text(sha(HERE/'delivery-payload.tar.gz')+'  delivery-payload.tar.gz\n',encoding='utf-8',newline='\n')
    print(json.dumps({'files':len(names),'document_links':links,'payload_bytes':(HERE/'delivery-payload.tar.gz').stat().st_size}))

if __name__=='__main__': main()
