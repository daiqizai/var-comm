"""Verify shipped artifacts independently of training data and GPU availability."""
import hashlib
import subprocess
import sys

import torch
from zca_rae.dit import DiT

from kronecker_rae.bridge import ConditionalCovAlignDiT, AnisotropicBridgeCovAlignDiT
from kronecker_rae.env import ROOT, CHECKPOINTS, ISOTROPIC, RECTANGULAR, STAIRCASE


def test_checkpoint_manifest():
    checksums = (CHECKPOINTS / "SHA256SUMS").read_text().splitlines()
    assert {line.split()[1] for line in checksums} == {p.name for p in CHECKPOINTS.glob("*.pt")}
    for line in checksums:
        expected, name = line.split()
        assert hashlib.sha256((CHECKPOINTS / name).read_bytes()).hexdigest() == expected


def test_checkpoint_keys_and_shapes():
    # The base DiT alone would consume hundreds of MB. Only shapes are needed.
    with torch.device("meta"):
        conditional = ConditionalCovAlignDiT(DiT())
        bridge = AnisotropicBridgeCovAlignDiT(conditional)
    for path in (ISOTROPIC, RECTANGULAR, STAIRCASE):
        model = conditional if path == ISOTROPIC else bridge
        saved = torch.load(path, weights_only=True, map_location="cpu")
        expected = {k: p.shape for k, p in model.named_parameters() if p.requires_grad}
        assert {k: v.shape for k, v in saved.items()} == expected
        assert all(torch.isfinite(v).all() for v in saved.values())


def test_derived_tables():
    tables = ROOT / "paper/tables"
    assert len(list(tables.glob("tab*.tex"))) == 7
    assert (tables / "metrics_macros.tex").is_file()
    subprocess.run([sys.executable, ROOT / "scripts/derive_tables.py", "--check"], check=True)
