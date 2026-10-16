"""Verify transport archive against its captured SHA and every metadata source."""
from pathlib import Path
import hashlib,json,re,tarfile
e=Path(__file__).resolve().parent
log=(e/'model-collection-transport.log').read_text(encoding='utf-8')
expected=re.search(r'model_archive_sha256=([0-9a-f]{64})',log).group(1)
archive=e/'model-evidence.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
with tarfile.open(archive) as stream:
    for item in stream.getmembers():
        target=(e/item.name).resolve()
        assert e in target.parents and item.isfile(),item.name
    stream.extractall(e,filter='data')
manifest=json.loads((e/'model-source-manifest.json').read_bytes())
for item in manifest['files']:
    data=(e/item['name']).read_bytes()
    assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],item
receipt={'schema':'cpu_scalar_pool_n32_local_recovery_v1','archive_sha256':expected,
    'verified_source_files':len(manifest['files']),'all_source_metadata_bytes_and_sha_verified':True,
    'scientific_arrays_downloaded':False,'old_references_opened_or_bulk_hashed':False}
(e/'model-recovery-verification.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n',encoding='utf-8')
print(json.dumps(receipt,sort_keys=True))
