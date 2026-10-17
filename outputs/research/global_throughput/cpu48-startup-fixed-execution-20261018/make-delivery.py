"""After reviewed commit, create a complete v2 recovery bundle; no network push."""
import hashlib
import json
from pathlib import Path
import subprocess

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
REFS=['refs/heads/research/global-throughput','refs/heads/codex/global-cpu48-startup-fix-20261017',
 'refs/heads/codex/global-cpu48-independent-20261016','refs/heads/codex/global-cpu-scalar-pool-v3',
 'refs/heads/codex/global-cpu-physical-binding-v1','refs/heads/codex/global-cpu-physical-binding-v2']


def git(*args,cwd=ROOT):
    result=subprocess.run(['git',*args],cwd=cwd,capture_output=True,check=True)
    return result.stdout.decode('utf-8','replace'),result.stderr.decode('utf-8','replace')


def main():
    assert git('branch','--show-current')[0].strip()=='research/global-throughput'
    assert not git('status','--porcelain','--untracked-files=all')[0].strip()
    head=git('rev-parse','HEAD')[0].strip()
    refs={ref:git('rev-parse',ref)[0].strip() for ref in REFS}
    assert refs[REFS[1]]=='d47ecd91870b1f4d88c70758c8da7e3e341690bb'
    assert git('rev-parse','HEAD:jax_orchidee')[0].strip()=='62e90547ee8eadab387713397bb111c399c81b6c'
    bundle=OUT/f'global-cpu48-startup-fixed-execution-{head[:7]}.bundle'
    assert not bundle.exists()
    git('bundle','create','--version=2',str(bundle),*REFS)
    header=bundle.read_bytes().split(b'\n\n',1)[0].decode('utf-8')
    assert header.startswith('# v2 git bundle\n') and not any(line.startswith('-') for line in header.splitlines())
    advertised={line.split(' ',1)[1]:line.split(' ',1)[0] for line in git('bundle','list-heads',str(bundle))[0].splitlines()}
    assert advertised==refs
    mirror=OUT/f'delivery-mirror-{head[:7]}.git'
    assert not mirror.exists()
    clone=git('clone','--mirror',str(bundle),str(mirror))
    verify=git('--git-dir='+str(mirror),'bundle','verify',str(bundle))
    fsck=git('--git-dir='+str(mirror),'fsck','--full','--strict')
    for ref,expected in refs.items():
        assert git('--git-dir='+str(mirror),'rev-parse',ref)[0].strip()==expected
    (OUT/'bundle-verify.txt').write_text('CLONE\n'+''.join(clone)+'\nVERIFY\n'+''.join(verify)+'\nFULL STRICT FSCK\n'+''.join(fsck),encoding='utf-8')
    record={'schema':'cpu48-startup-fixed-execution-full-bundle-delivery-v1','status':'PASS','research_commit':head,
      'execution_pin':refs[REFS[1]],'bundle':str(bundle),'bytes':bundle.stat().st_size,'sha256':hashlib.sha256(bundle.read_bytes()).hexdigest(),
      'refs':refs,'bundle_version':2,'prerequisites':[],'fresh_mirror_all_refs_and_full_strict_fsck':'PASS',
      'remaining_git_dirty_paths':git('status','--porcelain','--untracked-files=all')[0].splitlines(),
      'no_GitHub_proxy_or_push_retry':True,'job_id':'15941055','submission_count':1,'remaining':0,
      'terminal_analysis':str(OUT/'terminal-analysis.json'),'source_code_changed_this_execution':False}
    (OUT/'bundle-receipt.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
