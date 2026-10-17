"""Run terminal-only metadata collection once, download and safely unpack."""
import tarfile
from remote_ops import OUT, REMOTE_OUT, remote, copy

assert not (OUT/'terminal-15941055').exists()
copy(OUT/'collect-terminal.sh',REMOTE_OUT+'/collect-terminal.sh')
stdout,_,_=remote("bash '"+REMOTE_OUT+"/collect-terminal.sh'\n",'terminal-collection',timeout=120)
copy(OUT/'terminal-15941055.tar.gz',REMOTE_OUT+'/terminal-15941055.tar.gz',download=True,timeout=120)
def unpack(path,target):
    target=target.resolve()
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            assert not member.issym() and not member.islnk()
            assert (target/member.name).resolve().is_relative_to(target)
        archive.extractall(target,filter='data')
unpack(OUT/'terminal-15941055.tar.gz',OUT)
protocol=OUT/'terminal-15941055/protocol-metadata.tar.gz'
if protocol.exists():
    unpack(protocol,OUT/'terminal-15941055/protocol')
print(stdout)
