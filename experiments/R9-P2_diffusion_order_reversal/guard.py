"""Install before scientific imports. All entry points use this CPU-only guard."""
import sys
import os
import json
import atexit
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
assert Path.cwd() == ROOT and sys.flags.optimize == 0
assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("OMP_NUM_THREADS") == "8"
assert sys.executable == "$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
sys.dont_write_bytecode = True
for key in ("XDG_CACHE_HOME", "TMPDIR", "HOME", "MPLCONFIGDIR"):
    os.environ[key] = str(ROOT / ".cache")
LABELS = ("LOCKED", "CONFIRM", "BFCL", "UCIHAR-CONFIRM9", "MIDD2006-CONFIRM5",
          "MIDD2014-Q-CONFIRM4", "OI-R6-CONFIRM128", "FSDD-HOLD-2SPK",
          "CORD-V2-TEST100", "FUNSD-TE50", "CLINC150-CONFIRM", "BBH-*-CONFIRM100",
          "OSCD-RGB-CONFIRM10", "LEVIRCD256-CONFIRM2048", "CELEBA20K-CONFIRM2440",
          "CHARTQA-TBL-CONFIRM1508")
pattern = re.compile("|".join(re.escape(s).replace(r"\*", ".*") for s in LABELS), re.I)
events = 0
violations = 0
log = ROOT / "results/holdout_guard_log.json"


def forbidden(path):
    return bool(pattern.search(os.fsdecode(path).replace("_", "-")))


def audit(event, args):
    global events, violations
    if event == "open" or event.startswith(("os.", "shutil.", "glob.", "pathlib.")) or event in (
            "sqlite3.connect", "ctypes.dlopen", "subprocess.Popen", "import"):
        events += 1
        paths = args[1:2] if event == "import" else args
        for path in paths:
            if isinstance(path, (str, bytes, os.PathLike)) and forbidden(path):
                violations += 1
                raise PermissionError("Holdout access denied")


sys.addaudithook(audit)
assert all(forbidden(s.replace("*", "sample")) for s in LABELS)
(ROOT / ".cache").mkdir(exist_ok=True)
log.parent.mkdir(exist_ok=True)


def save_log():
    records = json.loads(log.read_text())["runs"] if log.exists() else []
    records.append(dict(entry=Path(sys.argv[0]).name, events=events, violations=violations))
    log.write_text(json.dumps(dict(hook="sys.addaudithook", blocked=LABELS, runs=records,
                                   violations=sum(r["violations"] for r in records)), indent=2)+"\n")


atexit.register(save_log)
