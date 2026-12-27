"""Fixed-rate DCT-IV controls. Only bytes and the public codec mode reach decode."""
from functools import lru_cache

import numpy as np
from scipy.fft import dct, idct

FRAMES, WIDTH = 150, 320
BUDGET = {2: 375, 8: 1500}


@lru_cache(maxsize=1)
def dither_table():
    # Frame-local standard uniforms in frequency-bin order, shared across modes.
    return np.stack([np.random.default_rng(i).uniform(-.5, .5, WIDTH)
                     for i in range(FRAMES)])


def dither_values(indices, dither):
    return np.take_along_axis(dither_table(), indices, axis=1) if dither else 0.


def pack(x, k, dither):
    """Transmit 150 binary16 steps, then packed bin and signed level fields."""
    if x.shape != (FRAMES * WIDTH,) or not np.isfinite(x).all():
        raise ValueError("invalid clip")
    coeff = dct(x.reshape(FRAMES, WIDTH), type=4, norm="ortho")
    low = k == 2
    # 4 bits/frame: 5 possible bins x 3 levels. 64 bits/frame: 8 x (5+3).
    start, stop, count, limit = (2, 7, 1, 1) if low else (0, 32, 8, 3)
    idx = np.argsort(-np.abs(coeff[:, start:stop]), axis=1, kind="stable")[:, :count] + start
    selected = np.take_along_axis(coeff, idx, axis=1)
    # Round the step before quantization. The whole block sets the dynamic range.
    step = (np.max(np.abs(coeff), axis=1, keepdims=True) / limit).astype("<f2")
    delta = step.astype(np.float64)
    normalized = np.divide(selected, delta, out=np.zeros_like(selected), where=delta > 0)
    levels = np.rint(normalized + dither_values(idx, dither)).clip(-limit, limit).astype(int)
    if low:
        words = (3*(idx[:, 0]-start) + levels[:, 0]+1).astype(np.uint8)
        payload = ((words[::2] << 4) | words[1::2]).tobytes()
    else:
        payload = ((idx << 3) | (levels+3)).astype(np.uint8).tobytes()
    packet = step.tobytes() + payload
    if len(packet) != BUDGET[k]:
        raise ValueError("wrong packet size")
    return packet


def unpack(packet, dither):
    if len(packet) not in BUDGET.values():
        raise ValueError("wrong packet size")
    step = np.frombuffer(packet, "<f2", FRAMES).astype(np.float64)[:, None]
    words = np.frombuffer(packet, np.uint8, offset=2*FRAMES).astype(int)
    if len(packet) == BUDGET[2]:
        words = np.stack((words >> 4, words & 15), axis=1).reshape(FRAMES, 1)
        idx, levels = 2 + words//3, words%3 - 1
    else:
        words = words.reshape(FRAMES, 8)
        idx, levels = words >> 3, (words & 7) - 3
    coeff = np.zeros((FRAMES, WIDTH))
    np.put_along_axis(coeff, idx, step * (levels - dither_values(idx, dither)), axis=1)
    return idct(coeff, type=4, norm="ortho").ravel()
