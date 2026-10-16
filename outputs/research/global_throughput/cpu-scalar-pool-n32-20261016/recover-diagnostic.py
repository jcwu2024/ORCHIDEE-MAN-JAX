"""Verify and extract bounded no-model diagnostic metadata."""
from pathlib import Path
import hashlib,json,tarfile
e=Path(__file__).resolve().parent
archive=e/'diagnostic-evidence.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='c1b320bbc368564d7b0128f3b758c9310ca25013f72bf0f059711d773e0884d0'
with tarfile.open(archive) as stream:
    for item in stream.getmembers():
        path=(e/item.name).resolve(); assert e in path.parents and item.isfile()
    stream.extractall(e,filter='data')
manifest=json.loads((e/'diagnostic-source-manifest.json').read_bytes())
for item in manifest['files']:
    data=(e/item['name']).read_bytes(); assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256']
batch=json.loads((e/'diagnostic-15895364/batch.json').read_bytes())
print(json.dumps({'raw_files_verified':len(manifest['files']),'batch_topology':batch.get('task_topology'),'cgroup':batch['cgroup'],'all_top_level_keys':list(batch)},ensure_ascii=False,indent=2))
