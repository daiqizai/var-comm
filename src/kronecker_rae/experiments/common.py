"""Shared calibration, feature extraction and frozen model restoration."""
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch

from ..basis import (
    RECT, STAIR, KroneckerSpatialSpectralChannel, Support, analysis,
    calibrate_human_machine_utility, covariance_eigenbasis, dct_1d,
)
from ..bridge import ConditionalCovAlignDiT, AnisotropicBridgeCovAlignDiT
from ..data import load_ext400_with_labels, load_kodak24_256, rgb
from ..env import DATA_ROOT, RECTANGULAR
from ..lmmse import train_zero_decode_1000class_head
from ..metrics import FrozenEvaluator, Rich8Evaluator, conv_input, load_classifier
from ..models import load_adapter, load_official_rae_and_covalign, rae_encode_batches

SEED = 20261226


@dataclass
class Calibration:
    kron: KroneckerSpatialSpectralChannel
    head: torch.nn.Linear
    rect: dict[int, Support] = field(default_factory=dict)
    stair: dict[int, Support] = field(default_factory=dict)

    def supports(self, staircase=False):
        ranks = STAIR if staircase else RECT
        return {b: self.kron.allocate(*spec) for b, spec in ranks.items()}


def train_images(n):
    return np.load(DATA_ROOT / "train_15k.npy", mmap_mode="r")[:n]


def validation(dev):
    return rgb(np.load(DATA_ROOT / "val_500.npy", mmap_mode="r")[:64], dev)


def setup(dev, val, *, with_vae=False):
    rae, w, zca, cov, dit, vae = load_official_rae_and_covalign(dev, with_vae=with_vae)
    ev = FrozenEvaluator(dev)
    conv = load_classifier(dev)
    values, basis = covariance_eigenbasis(cov)
    order, scores = calibrate_human_machine_utility(rae, w, basis, values, val[:32], ev)
    return SimpleNamespace(
        dev=dev, rae=rae, w=w, zca=zca, dit=dit, vae=vae, ev=ev, conv=conv,
        values=values, basis=basis, order=order, scores=scores, dct=dct_1d(16, dev),
    )


def calibrate(m, train, *, save_tokens=True, prefixes=()):
    """Fit nested train-only moments and probes in one pass over the image bank."""
    n = len(train)
    bank = torch.empty((n, 256, 768), dtype=torch.float16) if save_tokens else None
    pooled = torch.empty((n, 768), device=m.dev)
    logits = torch.empty((n, 1000), device=m.dev)
    second = torch.zeros((16, 16, 768), device=m.dev, dtype=torch.float64)
    models = {}
    for start in range(0, n, 100):
        end = min(start + 100, n)
        batch = slice(start, end)
        x = rgb(train[batch], m.dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            z = m.rae.encode(x).float()
            logits[batch] = m.conv(conv_input(x)).float()
        pooled[batch] = z.mean(1)
        y = m.w(z)
        if bank is not None:
            bank[batch] = y.half().cpu()
        second += analysis(y, m.dct, m.basis).double().square().sum(0)
        if end in prefixes or end == n:
            kron = KroneckerSpatialSpectralChannel(
                m.dct, m.basis, (second / end).float(), m.order, m.scores
            )
            torch.manual_seed(SEED)
            head = train_zero_decode_1000class_head(pooled[:end], logits[:end])
            models[end] = Calibration(kron, head)
    return models, bank


def restore(dev, *, with_baselines=False):
    """Recompute the Train4K prior and probe and load the released rectangular adapter."""
    val = validation(dev)
    m = setup(dev, val, with_vae=with_baselines)
    models, _ = calibrate(m, train_images(4000), save_tokens=False)
    m.kron, m.head = models[4000].kron, models[4000].head
    m.bridge = AnisotropicBridgeCovAlignDiT(ConditionalCovAlignDiT(m.dit))
    load_adapter(m.bridge, RECTANGULAR)
    m.bridge.eval().requires_grad_(False)
    m.rich = Rich8Evaluator(m.ev, dev, m.conv)
    if with_baselines:
        from ..baselines import load_official_swinjscc_256

        m.swin = load_official_swinjscc_256(dev)
        m.val16 = val[:16]
    return m


@dataclass
class Cohort:
    x: torch.Tensor
    z: torch.Tensor
    y: torch.Tensor
    dino: torch.Tensor
    labels: np.ndarray | None = None


def cohort(m, x, labels=None):
    z = rae_encode_batches(m.rae, x, bs=32)
    return Cohort(x, z, m.w(z), m.ev.dino_tokens(x), labels)


def prepare_training(n, with_vae=False):
    dev = torch.device("cuda:0")
    torch.manual_seed(SEED)
    val = validation(dev)
    m = setup(dev, val, with_vae=with_vae)
    train = train_images(n)
    calibrated, bank = calibrate(m, train)
    m.kron, m.head = calibrated[n].kron, calibrated[n].head
    ext, labels, _ = load_ext400_with_labels()
    m.val = cohort(m, val)
    m.ext = cohort(m, rgb(ext[200:400], dev), labels[200:400])
    m.kodak = cohort(m, load_kodak24_256(dev))
    return m, bank, rgb(train[:1024], "cpu").half()
