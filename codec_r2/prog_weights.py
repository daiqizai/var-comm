"""The only parameters in a progressive checkpoint are replacements for pretrained tensors."""
import gzip
import hashlib
import json
from pathlib import Path
import torch

PREFIXES = (('enc.', 'dec.', 'y_spatial_prior', 'q_scale_'),
            ('encoder.', 'decoder.', 'recon_generation_net.', 'y_spatial_prior.', 'q_'))
DEFAULT = Path(__file__).with_name('checkpoints') / 'dcvc_prog_r2.pt'


def ensure_checkpoint(path=DEFAULT):
    path = Path(path)
    if path.exists():
        return path
    manifest_path = path.parent / 'shards' / 'dcvc_prog_r2.manifest.json'
    if path.name == DEFAULT.name and manifest_path.exists():
        meta = json.loads(manifest_path.read_text())
        chunks = []
        for part in meta['parts']:
            part_file = manifest_path.parent / part['name']
            blob = part_file.read_bytes()
            if hashlib.sha256(blob).hexdigest() != part['sha256']:
                raise RuntimeError(f"shard checksum mismatch: {part['name']}")
            chunks.append(blob)
        raw = gzip.decompress(b''.join(chunks))
        if hashlib.sha256(raw).hexdigest() != meta['target_sha256']:
            raise RuntimeError('reassembled dcvc_prog_r2.pt checksum mismatch')
        tmp = path.with_suffix('.pt.tmp')
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(raw)
        tmp.replace(path)
    return path


def install(path, *pairs):
    path = ensure_checkpoint(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    seen = set()
    for pair in pairs:
        for net, name, prefix in zip(pair, ('i', 'p'), PREFIXES):
            if id(net) in seen:
                continue
            seen.add(id(net))
            params = dict(net.named_parameters())
            expected = {k for k in params if k.startswith(prefix)}
            state = checkpoint[name]
            if set(state) != expected or any(
                    state[k].shape != params[k].shape or state[k].dtype != params[k].dtype
                    for k in expected):
                raise ValueError(f'incompatible progressive {name} weights')
            net.load_state_dict(state, strict=False)
    return checkpoint['step']
