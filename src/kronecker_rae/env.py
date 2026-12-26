"""Portable asset locations and on-demand native decoder build."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"
DATA_ROOT = Path(os.environ.get("KRON_RAE_DATA_DIR", ROOT / "data")).expanduser().resolve()
WEIGHTS = Path(os.environ.get("KRON_RAE_WEIGHTS_DIR", ROOT / "weights")).expanduser().resolve()
BPGENC_BIN = os.environ.get("BPGENC_BIN", "bpgenc")
BPGDEC_BIN = os.environ.get("BPGDEC_BIN", "bpgdec")
ISOTROPIC = CHECKPOINTS / "isotropic_cond_flow_lora16.pt"
RECTANGULAR = CHECKPOINTS / "rectangular_anisobridge_train4k.pt"
STAIRCASE = CHECKPOINTS / "staircase_anisobridge_train10k.pt"


def build_nr_decoder() -> Path:
    """Compile on first use or when the source changes. Publish only complete builds."""
    source = ROOT / "csrc/nr_decode.cpp"
    library = ROOT / "build/nr_decode.so"
    if not library.exists() or source.stat().st_mtime_ns > library.stat().st_mtime_ns:
        library.parent.mkdir(exist_ok=True)
        target = library.with_suffix(f".{os.getpid()}.so")
        try:
            subprocess.run(["g++", "-O3", "-shared", "-fPIC", source, "-o", target], check=True)
            target.replace(library)
        finally:
            target.unlink(missing_ok=True)
    return library


if __name__ == "__main__":
    print(build_nr_decoder())
