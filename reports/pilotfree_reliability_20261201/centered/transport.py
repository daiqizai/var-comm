import base64
import json
import subprocess
import sys
import zlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import transport_probe as link

TARGET=link.DEST+"/centered"
TEMP=link.TEMP+"/centered"


def upload():
    task={}
    for name in ("run_centered.py","launch.py","protocol.json"):
        file=HERE/name
        if file.suffix==".py":
            compile(file.read_bytes(),str(file),"exec")
        task[name]=base64.b64encode(file.read_bytes()).decode()
    blob=base64.b64encode(zlib.compress(json.dumps(task).encode())).decode()
    code=f"""import base64,json,zlib
from pathlib import Path
for dst in ({TARGET!r},{TEMP!r}):
 d=Path(dst)
 assert all(not p.is_symlink() for p in (d,*d.parents))
 d.mkdir(exist_ok=True)
for n,data in json.loads(zlib.decompress(base64.b64decode({blob!r}))).items():
 p=Path({TARGET!r})/n;b=base64.b64decode(data)
 if p.exists():assert not p.is_symlink() and p.stat().st_nlink==1 and p.read_bytes()==b
 else:
  with p.open('xb') as f:f.write(b)
print('bound three files')
"""
    print(link.remote(code).decode())


def get():
    code=f"""import base64,json,zlib
from pathlib import Path
d=Path({TARGET!r})/'result';j=Path({TEMP!r})/'job'
assert json.loads((j/'wait.json').read_text())['actual_wait']==0
fs={{str(p.relative_to(d)):p for p in d.rglob('*') if p.is_file()}}
for n in ['wait.json','process.json','registration.json']:fs['worker_'+n]=j/n
assert all(not p.is_symlink() and p.stat().st_nlink==1 for p in fs.values())
print(base64.b64encode(zlib.compress(json.dumps({{n:base64.b64encode(p.read_bytes()).decode() for n,p in fs.items()}}).encode())).decode())
"""
    out=HERE/"result"
    for name,encoded in json.loads(zlib.decompress(base64.b64decode(link.remote(code)))).items():
        f=out/name
        assert out in f.resolve().parents
        f.parent.mkdir(exist_ok=True,parents=True)
        data=base64.b64decode(encoded)
        if f.exists():
            assert f.read_bytes()==data
        else:
            with f.open("xb") as stream:
                stream.write(data)


if __name__=="__main__":
    if sys.argv[1]=="upload":
        upload()
    elif sys.argv[1]=="start":
        subprocess.run(link.SSH+[f"cd {TARGET} && python3 -Bu launch.py"],check=True)
    elif sys.argv[1]=="get":
        get()
