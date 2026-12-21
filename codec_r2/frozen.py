"""Read-only DCVC-RT dependency adapter and cal data loader."""
import os, sys, json
from pathlib import Path
if os.getenv("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or os.getenv("CUDA_VISIBLE_DEVICES") is None:
    raise RuntimeError("Source codec_r2/env.sh before importing the codec")
REPO = Path(__file__).resolve().parents[1]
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

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
import torch.nn.functional as F
from src.models.video_model import DMC
from src.models.image_model import DMCI
from src.utils.common import get_state_dict
from src.utils.transforms import rgb2ycbcr, ycbcr2rgb
from src.layers.cuda_inference import CUSTOMIZED_CUDA_INFERENCE, round_and_to_int8
import numpy as np
assert not CUSTOMIZED_CUDA_INFERENCE


def models(entropy=True, device="cuda"):
    i, p = DMCI(), DMC()
    for net, k in zip((i, p), ('image', 'video')):
        net.load_state_dict(
            get_state_dict(str(PILOT) + f'/pretrained_dcvc/checkpoints/cvpr2025_{k}.pth.tar'))
        net.requires_grad_(False).eval().to(device)
        if not entropy: continue
        net.update()
        net.set_use_two_entropy_coders(False)
    return i, p


def tensor(a):
    return torch.from_numpy(a).cuda().permute(0, 3, 1, 2).contiguous().float() / 255


def names(split):
    if split not in ("cal", "fit"): raise ValueError(split)
    count = 20 if split == "cal" else 40
    seqs = json.loads((META_DIR / 'davis.json').read_text())['sequences']
    result = [s['name'] for s in seqs if s['split'] == split]
    assert len(result) == len(set(result)) == count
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


def endpoint(device, native_tables=False, channels_last=True):
    """Independent entropy state, with either native or archived R1 CDFs."""
    nets = models(native_tables, device)
    if not native_tables:
        from src.models.entropy_models import EntropyCoder
        with np.load(Path(__file__).parent / 'checkpoints/frozen_cdf.npz') as tables:
            for j, net in enumerate(nets):
                ec = net.entropy_coder = EntropyCoder()
                for k, m in enumerate([net.gaussian_encoder, net.bit_estimator_z]):
                    m.entropy_coder = ec
                    m.set_cdf_info(*(torch.from_numpy(tables[f'arr_{j}_{k}_{l}'])
                                     for l in range(3)))
                    m.cdf_group_index = ec.add_cdf(*m.get_cdf_info())
                net.set_use_two_entropy_coders(False)
    if str(device) == 'cpu' and channels_last:
        for net in nets:
            net.to(memory_format=torch.channels_last)
    return nets
