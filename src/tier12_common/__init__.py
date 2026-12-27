"""Shared read-only offline datasets, pretrained backbones, and multi-metric evaluator
for the Tier 1 x Tier 2 AI-Native Channel-Adaptive Semantic Communication Lab.
"""
from .paths import setup_offline_env
setup_offline_env()

from .data import load_coco, load_imagenet300, load_kodak24
from .metrics import ImageEvaluator, basic_metrics, paired_bootstrap_ci, atomic_json_dump
from .backbones import (
    load_sd15_vae,
    load_frozen_vqvae,
    load_official_swinjscc,
    swinjscc_encode,
    swinjscc_decode,
)

__all__ = [
    "setup_offline_env",
    "load_coco",
    "load_imagenet300",
    "load_kodak24",
    "ImageEvaluator",
    "basic_metrics",
    "paired_bootstrap_ci",
    "atomic_json_dump",
    "load_sd15_vae",
    "load_frozen_vqvae",
    "load_official_swinjscc",
    "swinjscc_encode",
    "swinjscc_decode",
]
