"""Local, offline runtime for R1-P3. No shared environment changes."""
import importlib.util
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
BASE = Path('$SEMCOM_DATA_ROOT')
SD = BASE / 'external_l1_l2_parallel_verify_20261226/checkpoints/sd15_fp16'

os.environ.update(
    CUDA_VISIBLE_DEVICES='3',
    TMPDIR=str(BASE / 'code/.semcom_lead_cache/tmp'),
    HF_HUB_OFFLINE='1',
    MKL_NUM_THREADS='1',
    OMP_NUM_THREADS='2',
    OPENBLAS_NUM_THREADS='1',
)
for key in ['HF_HOME', 'TORCH_HOME', 'MPLCONFIGDIR', 'CUDA_CACHE_PATH',
            'XDG_CACHE_HOME', 'TRITON_CACHE_DIR']:
    os.environ[key] = str(ROOT / '.cache' / key)
(ROOT / '.tmp').mkdir(exist_ok=True)
tempfile.tempdir = str(ROOT / '.tmp')


@contextmanager
def visual_imports():
    """Skip optional chat and audio packages with missing dependencies."""
    find = importlib.util.find_spec

    def available(name, *args, **kwargs):
        if name in {'jinja2', 'librosa', 'torchaudio'}:
            return None
        return find(name, *args, **kwargs)

    importlib.util.find_spec = available
    try:
        yield
    finally:
        importlib.util.find_spec = find
