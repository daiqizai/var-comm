"""Record process identity, inputs, and real exit for the bounded follow-ups."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_job import BASE, CHECK, HERE, PYTHON, RUN, save


def main(role, gpu, owner):
    reg = RUN / ("job_" + role)
    prev = RUN / ("job_images" if role == "extended" else "job_extended")
    assert json.loads((prev / "wait.json").read_text())["actual_wait"] == 0
    assert not any(p.is_symlink() for p in (HERE, CHECK, RUN))
    ext = CHECK.parent / (CHECK.name + "_convergence")
    if role == "extended":
        script = "extend.py"
        args = ["--initial", HERE / "images", "--initial-checkpoints", CHECK,
                "--out", HERE / "extended", "--checkpoints", ext]
    else:
        script = "examples.py"
        args = ["--trial", HERE / "extended", "--checkpoints", ext, "--out", HERE / "examples"]
    if not owner:
        if (HERE / role).exists():
            raise FileExistsError(str(HERE / role))
        stats = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
            "--query-gpu=memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True).strip().split(",")
        free, use, temp = map(int, stats)
        if free < 24000 or use > 35 or temp > 78:
            raise RuntimeError(f"Device availability changed: {stats}")
        reg.mkdir(exist_ok=False)
        files = [script, "followup_job.py", "convergence_protocol.json", "run_job.py", "protocol.json",
                 "digital.py", "analytic.py", "train_evaluate.py"]
        hashes = {x: hashlib.sha256((HERE / x).read_bytes()).hexdigest() for x in files}
        save(reg / "registration.json", dict(role=role, gpu=gpu, sources=hashes, start=time.time(),
                                             limit_seconds=5400, free_mib=free, utilization_pct=use))
        with (reg / "owner.log").open("xb") as f:
            p = subprocess.Popen([sys.executable, "-B", __file__, role, str(gpu), "--owner"],
                stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
        print("owner", p.pid, flush=True)
        return
    for n, expected in json.loads((reg / "registration.json").read_text())["sources"].items():
        assert hashlib.sha256((HERE / n).read_bytes()).hexdigest() == expected
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUBLAS_WORKSPACE_CONFIG=":4096:8",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    start = time.monotonic()
    with (reg / "worker.log").open("xb") as f:
        child = subprocess.Popen([str(PYTHON), "-uB", str(HERE / script), *map(str, args)],
            cwd=HERE, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=f)
        save(reg / "process.json", dict(owner=os.getpid(), child=child.pid,
            start_ticks=Path(f"/proc/{child.pid}/stat").read_text().split()[21]))
        timed_out = False
        try:
            rc = child.wait(timeout=5400)
        except subprocess.TimeoutExpired:
            timed_out = True
            child.terminate()
            try:
                rc = child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                rc = child.wait()
    save(reg / "wait.json", dict(actual_wait=rc, timeout=timed_out, seconds=time.monotonic()-start))
    sys.exit(rc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=["extended", "examples"])
    p.add_argument("gpu", type=int)
    p.add_argument("--owner", action="store_true")
    a = p.parse_args()
    main(a.role, a.gpu, a.owner)
