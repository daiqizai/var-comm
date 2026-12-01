"""Launch one bounded evaluation from immutable regular files and record its real wait."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
B = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
JOB = B/"liberai-tmp/liulu/liulu-var-comm/causal_bottleneck_shuffle_v2_20261201/job"
PY = B/"code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"


def write(path,value):
    with path.open("x") as f:
        json.dump(value,f,indent=2)


def main():
    gpu=sys.argv[1]
    if len(sys.argv)==2:
        gate = B/"liberai-tmp/liulu/liulu-var-comm/causal_bottleneck_oracle_20261201/job/wait.json"
        assert json.loads(gate.read_text())["actual_wait"] == 0, gate
        JOB.mkdir(exist_ok=False)
        with (JOB/"owner.log").open("x") as log:
            proc=subprocess.Popen([sys.executable,"-B",__file__,gpu,"owner"],cwd=HERE,
                                  stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        print("registered owner",proc.pid)
        return
    start=time.time()
    scripts=("protocol.json","run_interleave.py","launch.py")
    write(JOB/"registration.json",dict(gpu=gpu,wall_limit_s=1800,start=start,
          hashes={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in scripts}))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4",
             MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",CUBLAS_WORKSPACE_CONFIG=":4096:8",MPLCONFIGDIR=str(JOB/"mpl"))
    with (JOB/"worker.log").open("x") as log:
        p=subprocess.Popen([str(PY),"-Bu",str(HERE/"run_interleave.py")],cwd=HERE,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        write(JOB/"process.json",dict(pid=p.pid,owner=os.getpid(),start_ticks=Path(f"/proc/{p.pid}/stat").read_text().split()[21]))
        try:
            rc=p.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            p.terminate()
            try: rc=p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill(); rc=p.wait()
    write(JOB/"wait.json",dict(actual_wait=rc,end=time.time(),wall_seconds=time.time()-start))
    sys.exit(rc)


if __name__=="__main__":
    main()
