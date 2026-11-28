"""Launch the two fixed SISO receiver studies independently and retain real wait receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


BASE = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
HERE = Path(__file__).resolve().parent
RUN = BASE / "liberai-tmp/liulu/liulu-var-comm/shiftrx_method_20261129_v1"
PYTHON = BASE / "code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
CHECK = BASE / "liberai-checkpoint/liulu/var_comm/shiftrx_method_20261129_v1"
SCRIPTS = {"images": ["digital.py", "analytic.py", "train_evaluate.py"],
           "adaptation": ["digital.py", "adaptation.py"]}


def save(path, data):
    with path.open("x") as fp:
        json.dump(data, fp, indent=2)


def main(role, gpu, owner):
    job = RUN / ("job_" + role)
    if not owner:
        if (HERE / role).exists() or (role == "images" and CHECK.exists()):
            raise FileExistsError("Existing output; inspect completion and checkpoints")
        gpu_rows = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
            "--query-gpu=memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True).strip().split(",")
        free, active, temp = map(int, gpu_rows)
        if free < 24000 or active > 35 or temp > 78:
            raise RuntimeError(f"Device availability changed: {gpu_rows}")
        job.mkdir(exist_ok=False)
        hashes = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()
                  for n in SCRIPTS[role] + ["run_job.py", "protocol.json"]}
        save(job / "registration.json", dict(role=role, gpu=gpu, free_mib=free, utilization_pct=active,
                                             temp_c=temp, sources=hashes, start=time.time(), limit_seconds=5400))
        with (job / "owner.log").open("xb") as f:
            p = subprocess.Popen([sys.executable, "-B", __file__, role, str(gpu), "--owner"],
                stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
        print("owner", p.pid, flush=True)
        return
    for name, expected in json.loads((job / "registration.json").read_text())["sources"].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected
    args = ([str(HERE / "train_evaluate.py"), "--out", str(HERE / role), "--checkpoints", str(CHECK)]
            if role == "images" else [str(HERE / "adaptation.py"), str(HERE / role)])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUBLAS_WORKSPACE_CONFIG=":4096:8",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    start = time.monotonic()
    with (job / "worker.log").open("xb") as log:
        child = subprocess.Popen([str(PYTHON), "-uB", *args], cwd=HERE, env=env,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        ticks = Path(f"/proc/{child.pid}/stat").read_text().split()[21]
        save(job / "process.json", dict(owner=os.getpid(), child=child.pid, start_ticks=ticks))
        timeout = False
        try:
            rc = child.wait(timeout=5400)
        except subprocess.TimeoutExpired:
            timeout = True
            child.terminate()
            try:
                rc = child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                rc = child.wait()
    save(job / "wait.json", dict(actual_wait=rc, timeout=timeout, seconds=time.monotonic()-start))
    sys.exit(rc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=SCRIPTS)
    parser.add_argument("gpu", type=int)
    parser.add_argument("--owner", action="store_true")
    args = parser.parse_args()
    main(args.role, args.gpu, args.owner)
