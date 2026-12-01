"""Transfer bounded small files to the established A800 and relay the worker receipt."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zlib

HERE=Path(__file__).resolve().parent
B="/mnt/pfs/pfs-yc2F4O/modelTeam"
DEST=B+"/code/liulu/analysis/var_comm_causal_bottleneck_shuffle_v2_20261201"
TEMP=B+"/liberai-tmp/liulu/liulu-var-comm/causal_bottleneck_shuffle_v2_20261201"
SSH=["ssh","-T","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ForwardAgent=no",
     "-o","ConnectTimeout=7","-p","8415","10.64.112.3"]


def remote(code):
    p=subprocess.run(SSH+["python3 -Bu -"],input=code.encode(),capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace")[-2500:])
    return p.stdout


def upload():
    names=("run_interleave.py","protocol.json","launch.py")
    files={k:base64.b64encode((HERE/k).read_bytes()).decode() for k in names}
    payload=base64.b64encode(zlib.compress(json.dumps(files).encode())).decode()
    code=f"""import base64,hashlib,json,zlib
from pathlib import Path
for s in ({DEST!r},{TEMP!r}):
 p=Path(s)
 assert not any(x.is_symlink() for x in (p,*p.parents))
 p.mkdir(exist_ok=True)
for n,d in json.loads(zlib.decompress(base64.b64decode({payload!r}))).items():
 p=Path({DEST!r})/n;b=base64.b64decode(d)
 if p.exists():assert not p.is_symlink() and p.stat().st_nlink==1 and p.read_bytes()==b
 else:
  with p.open('xb') as fp:fp.write(b)
 print(n,hashlib.sha256(b).hexdigest())
"""
    print(remote(code).decode())


def download():
    code=f"""import base64,json,zlib
from pathlib import Path
d=Path({DEST!r}); tmp=Path({TEMP!r})/'job'
assert json.loads((tmp/'wait.json').read_text())['actual_wait']==0
entries={{str(f.relative_to(d)):f for f in (d/'result').rglob('*') if f.is_file()}}
for n in ('registration.json','process.json','wait.json'):entries['result/worker_'+n]=tmp/n
assert all(not p.is_symlink() and p.stat().st_nlink==1 for p in entries.values())
print(base64.b64encode(zlib.compress(json.dumps({{n:base64.b64encode(p.read_bytes()).decode() for n,p in entries.items()}}).encode())).decode())
"""
    data=json.loads(zlib.decompress(base64.b64decode(remote(code))))
    for name,v in data.items():
        path=HERE/name
        assert HERE in path.resolve().parents
        path.parent.mkdir(exist_ok=True,parents=True)
        content=base64.b64decode(v)
        if path.exists():
            assert path.read_bytes()==content
        else:
            with path.open("xb") as f:f.write(content)
    print("fetched",len(data),"files")


if __name__=="__main__":
    if sys.argv[1]=="upload":
        upload()
    elif sys.argv[1]=="start":
        subprocess.run(SSH+[f"cd {DEST} && python3 -Bu launch.py {int(sys.argv[2])}"],check=True)
    elif sys.argv[1]=="status":
        code=f"""from pathlib import Path
p=Path({TEMP!r})/'job'
for n in ('process.json','wait.json','owner.log','worker.log'):
 f=p/n
 if f.exists():print(n,f.read_text(errors='replace')[-700:])
"""
        print(remote(code).decode(errors="replace"))
    elif sys.argv[1]=="get":
        download()
