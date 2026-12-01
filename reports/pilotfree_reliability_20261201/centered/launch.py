import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
B=Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
RUNTIME=B/"liberai-tmp/liulu/liulu-var-comm/pilotfree_reliability_20261201"
JOB=RUNTIME/"centered"/"job"
PY=B/"code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"


def write(path, data):
    with path.open("x") as f:
        json.dump(data,f,indent=2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert json.loads((RUNTIME/"job"/"wait.json").read_text())["actual_wait"]==0
    primary=json.loads((RUNTIME/"job"/"registration.json").read_text())
    assert primary["gpu"]=="3"
    for name,sha in primary["hashes"].items():
        assert digest(HERE.parent/name)==sha
    assert json.loads((HERE.parent/"result"/"implicit_mean.json").read_text())["cross_split_stable_energy_fraction"]>=.10
    if len(sys.argv)==1:
        JOB.mkdir(exist_ok=False)
        with (JOB/"owner.log").open("x") as log:
            proc=subprocess.Popen([sys.executable,"-B",__file__,"owner"],cwd=HERE,stdin=subprocess.DEVNULL,
                stdout=log,stderr=log,start_new_session=True)
        print("registered",proc.pid)
        return
    start=time.time()
    write(JOB/"registration.json",dict(start=start,limit_seconds=1800, device=3,
        parent_registration=digest(RUNTIME/"job"/"registration.json"),
        hashes={p:digest(HERE/p) for p in ("run_centered.py","launch.py","protocol.json")}))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="3",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4",
             MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",CUBLAS_WORKSPACE_CONFIG=":4096:8",MPLCONFIGDIR=str(JOB/"mpl"))
    with (JOB/"worker.log").open("x") as log:
        proc=subprocess.Popen([str(PY),"-Bu",str(HERE/"run_centered.py")],env=env,cwd=HERE,
                              stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        write(JOB/"process.json",dict(pid=proc.pid,owner=os.getpid(),start_ticks=Path(f"/proc/{proc.pid}/stat").read_text().split()[21]))
        try:
            rc=proc.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                rc=proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc=proc.wait()
    write(JOB/"wait.json",dict(actual_wait=rc,end=time.time(),wall_seconds=time.time()-start))
    sys.exit(rc)


if __name__=="__main__":
    main()
