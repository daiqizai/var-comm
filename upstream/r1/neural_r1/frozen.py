"""Read-only DCVC-RT dependency adapter and cal data loader."""
import os, sys, json
from pathlib import Path
if os.getenv("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or os.getenv("CUDA_VISIBLE_DEVICES") is None:
    raise RuntimeError("Source env.sh before importing the codec")
REPO = Path(__file__).resolve().parents[3]
BASE = REPO.parent
CORE = Path(os.getenv("S2_NEURAL_CORE", REPO / 'upstream/neural_core'))
if not CORE.exists():
    CORE = BASE / 's2_wnvc_twc_flagship_20261216/neural_core'
if os.getenv("PILOT"):
    PILOT = Path(os.environ["PILOT"])
elif (REPO / 'pretrained_dcvc/checkpoints/cvpr2025_image.pth.tar').exists():
    PILOT = REPO
else:
    PILOT = BASE / 'semvideo_dual_pilot_20261216'
META_DIR = REPO / 'upstream/ref/data'
DATA = Path(os.getenv("S2_DATA_DIR", BASE / 'analysis/dir2_causal_video_binning_20261207/data'))
if not META_DIR.exists():
    META_DIR = DATA
sys.path.insert(0, str(CORE / 'src/cpp'))
sys.path.insert(1, str(CORE))
import torch

torch.cuda.set_per_process_memory_fraction(.16)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
assert torch.cuda.device_count() == 1
import torch.nn.functional as F
from src.models.video_model import DMC
from src.models.image_model import DMCI
from src.utils.common import get_state_dict
from src.utils.transforms import rgb2ycbcr, ycbcr2rgb
from src.layers.cuda_inference import CUSTOMIZED_CUDA_INFERENCE, round_and_to_int8
import numpy as np
assert not CUSTOMIZED_CUDA_INFERENCE


def models(entropy=True):
    i, p = DMCI(), DMC()
    for net, k in zip((i, p), ('image', 'video')):
        net.load_state_dict(
            get_state_dict(str(PILOT) + f'/pretrained_dcvc/checkpoints/cvpr2025_{k}.pth.tar'))
        net.requires_grad_(False).eval().cuda()
        if not entropy: continue
        net.update()
        net.set_use_two_entropy_coders(False)
    return i, p


def tensor(a):
    return torch.from_numpy(a).cuda().permute(0, 3, 1, 2).contiguous().float() / 255


def names(split):
    if split != 'cal': raise ValueError(split)
    count = 10
    seqs = json.loads((META_DIR / 'davis.json').read_text())['sequences']
    result = [s['name'] for s in seqs if s['split'] == split][:count]
    assert len(set(result)) == count
    return result


def load(split):
    local_split = REPO / 'ctrl_arena_r2/data' / split
    for name in names(split):
        cand = local_split / f'{name}.npz'
        src = cand if cand.exists() else (DATA / 'davis' / f'{name}.npz')
        with np.load(src) as f:
            yield name, tensor(f['frames'])


def dump(path, data):
    tmp = Path(path + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
