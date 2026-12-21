"""Materialize R1 CUDA tables once for CPU-only canonical decoding."""
from frozen import models
import numpy as np

if __name__ == '__main__':
    tables = {}
    for j, net in enumerate(models()):
        for k, m in enumerate([net.gaussian_encoder, net.bit_estimator_z]):
            for l, val in enumerate(m.get_cdf_info()):
                tables[f'arr_{j}_{k}_{l}'] = val
    np.savez_compressed('checkpoints/frozen_cdf.npz', **tables)
