"""Resolve local assets without changing the working directory or import path."""

import os
import subprocess
import sys
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[2]
_IN_TREE = (_SOURCE / "csrc/nr_decode.cpp").is_file()
ROOT = _SOURCE if _IN_TREE else Path.cwd()
ASSETS = _SOURCE if _IN_TREE else Path(sys.prefix) / "share/nr-soft-ddcm"
RESULTS = ROOT / "results"


def _directory(variable: str, default: str) -> Path:
    return Path(os.getenv(variable, ROOT / default)).expanduser().resolve()


DATA_DIR = _directory("NR_DDCM_DATA_DIR", "data")
WEIGHTS_DIR = _directory("NR_DDCM_WEIGHTS_DIR", "weights")
BPGENC_BIN = os.path.expanduser(os.getenv("BPGENC_BIN", "bpgenc"))
BPGDEC_BIN = os.path.expanduser(os.getenv("BPGDEC_BIN", "bpgdec"))
SD15_DIR = WEIGHTS_DIR / "sd15"
CONV_WEIGHTS = WEIGHTS_DIR / "convnext_tiny-983f1562.pth"
VAL500_PATH = DATA_DIR / "val_500.npy"


def build_decoder() -> Path:
    """Compile on first use or after a source change. Publish the library atomically."""
    source = ASSETS / "csrc/nr_decode.cpp"
    library = ROOT / "build/nr_decode.so"
    if not library.exists() or library.stat().st_mtime_ns < source.stat().st_mtime_ns:
        library.parent.mkdir(parents=True, exist_ok=True)
        target = library.with_suffix(f".{os.getpid()}.so")
        try:
            subprocess.run(["g++", "-O3", "-shared", "-fPIC", source, "-o", target], check=True)
            target.replace(library)
        finally:
            target.unlink(missing_ok=True)
    return library


if __name__ == "__main__":
    print(build_decoder())
