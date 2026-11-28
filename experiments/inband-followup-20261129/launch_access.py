"""Run the fixed activity-to-image follow-up once and record the real child wait status."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
B=Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
WORK=B/"liberai-tmp/liulu/liulu-var-comm/inband_followup_20261129_v1/job_access"
PY=B/"code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"


def save(name,data):
    with (WORK/name).open("x") as f:json.dump(data,f,indent=2)


if __name__=="__main__":
    gpu=int(sys.argv[1])
    if len(sys.argv)==2:
        WORK.mkdir(parents=True,exist_ok=False)
        with (WORK/"owner.log").open("x") as log:
            p=subprocess.Popen([sys.executable,"-B",__file__,str(gpu),"owner"],stdin=subprocess.DEVNULL,
                               stdout=log,stderr=log,start_new_session=True)
        print("access owner",p.pid)
    else:
        start=time.time()
        save("registration.json",dict(gpu=gpu,start=start,max_seconds=5400,hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest()
            for n in ("access_protocol.json","access_receive.py","launch_access.py")}))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",
                 OPENBLAS_NUM_THREADS="4",CUBLAS_WORKSPACE_CONFIG=":4096:8",MPLCONFIGDIR=str(WORK/"mpl"))
        with (WORK/"worker.log").open("x") as log:
            p=subprocess.Popen([str(PY),"-Bu",str(HERE/"access_receive.py")],env=env,cwd=HERE,stdin=subprocess.DEVNULL,
                               stdout=log,stderr=log)
            save("process.json",dict(owner=os.getpid(),child=p.pid,start_ticks=Path(f"/proc/{p.pid}/stat").read_text().split()[21]))
            try:rc=p.wait(timeout=5400)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:rc=p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
                    rc=p.wait()
        save("wait.json",dict(actual_wait=rc,wall_seconds=time.time()-start,end=time.time()))
        sys.exit(rc)
