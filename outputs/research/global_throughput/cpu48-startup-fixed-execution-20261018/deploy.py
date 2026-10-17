"""Deploy the exact accepted objects; metadata and shell dry-run only."""
import hashlib
import json
from remote_ops import OUT, REMOTE_OUT, remote, copy

ROOT = OUT.parents[3]
PREP = ROOT / 'outputs/research/global_throughput/cpu48-startup-fix-20261017'
PROJECT = '/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX'
REMOTE_PREP = PROJECT + '/runtime/outputs/research/global_throughput/cpu48-startup-fix-20261017'
CODE = PROJECT + '/runtime/worktrees/global-throughput-cpu48-startup-fix-20261017'
MIRROR = PROJECT + '/runtime/deployment/repository.git'
PIN = 'd47ecd91870b1f4d88c70758c8da7e3e341690bb'
REF = 'refs/heads/codex/global-cpu48-startup-fix-20261017'
BUNDLE = 'global-cpu48-startup-fix-295a885.bundle'
PROPOSAL = 'PROPOSED_CPU48_STARTUP_FIXED.sh'
HASHES = {BUNDLE: '1ffe5d3a2fbdbfaa22b2fca19291c38b7a47f7042de68d8caac46daec08848e6',
          PROPOSAL: 'c008067c04ba6152db4e6050482cc78db5d32854585f9be56c6718a302fab8e3',
          'scalar-admission.json': 'd7a831105bc2c4df6333014cb64535c463626fc50e9b689b8c7d5a0e70429c1a'}


def main():
    for name, expected in HASHES.items():
        assert hashlib.sha256((PREP / name).read_bytes()).hexdigest() == expected
    remote(f'''set -euo pipefail
test ! -e '{CODE}'
test ! -e '{REMOTE_OUT}'
mkdir '{REMOTE_OUT}'
mkdir -p '{REMOTE_PREP}'
test ! -e '{REMOTE_PREP}/{PROPOSAL}'
test ! -e '{REMOTE_PREP}/scalar-admission.json'
date -u +%FT%TZ > '{REMOTE_OUT}/deployment-start-utc.txt'
cp '{PROJECT}/runtime/deployment/registry.json' '{REMOTE_OUT}/registry-before.json'
/usr/bin/git --git-dir='{MIRROR}' show-ref > '{REMOTE_OUT}/mirror-refs-before.txt'
! /usr/bin/git --git-dir='{MIRROR}' show-ref --verify --quiet '{REF}'
''', 'deployment-path-claim')
    copy(PREP / BUNDLE, REMOTE_OUT + '/' + BUNDLE, timeout=120)
    for name in (PROPOSAL, 'scalar-admission.json'):
        copy(PREP / name, REMOTE_PREP + '/' + name)
    copy(OUT / 'authorization-ledger.json', REMOTE_OUT + '/authorization-ledger.json')
    script = f'''set -euo pipefail
cd '{REMOTE_OUT}'
printf '%s  %s\n' '{HASHES[BUNDLE]}' '{BUNDLE}' | sha256sum -c -
printf '%s  %s\n' '{HASHES[PROPOSAL]}' '{REMOTE_PREP}/{PROPOSAL}' | sha256sum -c -
printf '%s  %s\n' '{HASHES['scalar-admission.json']}' '{REMOTE_PREP}/scalar-admission.json' | sha256sum -c -
/usr/bin/git --git-dir='{MIRROR}' bundle verify '{REMOTE_OUT}/{BUNDLE}'
/usr/bin/git bundle list-heads '{REMOTE_OUT}/{BUNDLE}' > bundle-heads.txt
/usr/bin/git --git-dir='{MIRROR}' fetch '{REMOTE_OUT}/{BUNDLE}' '{REF}:{REF}'
[[ $(/usr/bin/git --git-dir='{MIRROR}' rev-parse '{REF}') == '{PIN}' ]]
/usr/bin/git --git-dir='{MIRROR}' show-ref > mirror-refs-after.txt
/usr/bin/git clone --no-hardlinks --branch codex/global-cpu48-startup-fix-20261017 '{REMOTE_OUT}/{BUNDLE}' '{CODE}'
(cd '{CODE}' && /usr/bin/git checkout --detach '{PIN}')
[[ $(cd '{CODE}' && /usr/bin/git rev-parse HEAD) == '{PIN}' ]]
[[ -z $(cd '{CODE}' && /usr/bin/git status --porcelain --untracked-files=all) ]]
test ! -e '{CODE}/.git/objects/info/alternates'
[[ $(cd '{CODE}' && /usr/bin/git rev-parse HEAD:jax_orchidee) == 75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba ]]
[[ $(cd '{CODE}' && /usr/bin/git rev-parse HEAD:configs) == bbfdd1648f1378daec29ddf0dc3e055c057a95d3 ]]
/usr/bin/git --version
bash --version | head -1
bash -n '{CODE}/scripts/hpc/slurm_global_cpu48_independent.sh'
bash '{REMOTE_PREP}/{PROPOSAL}' --dry-run
export CODE_DIR='{CODE}' EXPECTED_EXECUTION_COMMIT='{PIN}'
export CPU_REFERENCE_ADMISSION_RECORD='{REMOTE_PREP}/scalar-admission.json'
export EXPECTED_CPU_REFERENCE_ADMISSION_SHA256='{HASHES['scalar-admission.json']}'
bash '{CODE}/scripts/hpc/slurm_global_cpu48_independent.sh' --dry-run
date -u +%FT%TZ
'''
    stdout, _, _ = remote(script, 'deployment-verification', timeout=120)
    # This is only JSON/registry/ref metadata; no model or JAX on login nodes.
    update = f'''import datetime, hashlib, json, os
from pathlib import Path
root=Path('{REMOTE_OUT}')
registry=Path('{PROJECT}/runtime/deployment/registry.json')
raw=(root/'registry-before.json').read_bytes()
assert registry.read_bytes()==raw, 'registry changed concurrently; reconcile before update'
before=json.loads(raw.decode('utf-8'))
expected=json.loads({json.dumps((PREP/'bundle-receipt.json').read_text(encoding='utf-8'))})['refs']
heads=dict(line.split(' ',1)[::-1] for line in (root/'bundle-heads.txt').read_text().splitlines())
assert heads==expected, (heads,expected)
def refs(name):
 return dict(line.split(' ',1)[::-1] for line in (root/name).read_text().splitlines())
oldrefs=refs('mirror-refs-before.txt'); newrefs=refs('mirror-refs-after.txt')
assert '{REF}' not in oldrefs
assert newrefs.pop('{REF}')=='{PIN}'
assert newrefs==oldrefs, 'prior mirror refs changed'
key='global_cpu48_startup_fixed_single_20261018'
assert key not in before
record={{'schema':'cpu48_startup_fixed_single_execution_v1','state':'deployed_pending_single_submit','execution_commit':'{PIN}','execution_ref':'{REF}','code_dir':'{CODE}','evidence_dir':'{REMOTE_OUT}','clean_detached':True,'alternate_dependencies':[],'authorized':True,'maximum_submissions':1,'submission_count':0,'remaining':1,'nodes':12,'allocated_billing_CPUs':48,'GPUs':0,'wall_seconds':5400,'proposal_sha256':'{HASHES[PROPOSAL]}','admission_sha256':'{HASHES['scalar-admission.json']}','all_prior_registry_records_unchanged':True,'all_prior_mirror_refs_unchanged':True,'utc':datetime.datetime.utcnow().isoformat()+'Z'}}
after=dict(before); after[key]=record
assert all(after[k]==v for k,v in before.items())
tmp=registry.with_name('registry.json.cpu48-startup-fixed-20261018.tmp')
with tmp.open('x') as f: json.dump(after,f,indent=2,sort_keys=True); f.write('\\n')
assert registry.read_bytes()==raw
os.rename(str(tmp),str(registry))
(root/'registry-after.json').write_bytes(registry.read_bytes())
receipt=dict(record,registry_before_sha256=hashlib.sha256(raw).hexdigest(),registry_after_sha256=hashlib.sha256(registry.read_bytes()).hexdigest(),bundle_sha256='{HASHES[BUNDLE]}',target_shell_dry_run='PASS; no sbatch/model/JAX')
(root/'deployment-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\\n')
print(json.dumps(receipt,sort_keys=True))
'''
    remote("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/.venvs/orcjax_cpu/bin/python -B - <<'PY'\n" + update + "\nPY\n", 'deployment-registry-update')
    for name in ('deployment-receipt.json', 'registry-before.json', 'registry-after.json', 'mirror-refs-before.txt', 'mirror-refs-after.txt', 'bundle-heads.txt'):
        copy(OUT / name, REMOTE_OUT + '/' + name, download=True)
    ledger = json.loads((OUT/'authorization-ledger.json').read_text(encoding='utf-8'))
    ledger['state'] = 'deployed_pending_single_submit'
    (OUT/'authorization-ledger.json').write_text(json.dumps(ledger,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('DEPLOYED; exact pin, shell dry-run, new registry key; prior refs/records preserved')
    print(stdout[-2800:])


if __name__ == '__main__':
    main()
