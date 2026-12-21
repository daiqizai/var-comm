"""Causal PPV policy. Inputs are delayed dB observations, ACK bits and TX-local source costs."""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import numpy as np
import py3gpp as nr
from scipy.special import log_ndtr, logsumexp
from neural_r1.fbl_theory import MCS, X, W, ROOT, LN2, DB, offsets, ppv

ABLATIONS = ('full', 'no_var_tracking', 'no_ack_posterior', 'no_online_alpha', 'myopic_r0',
             'fixed_eta_57', 'two_mode_only')
KEYS = ('mono_bytes', 'base_bytes', 'detail_bytes', 'full_mse', 'base_map_mse', 'hold_mse',
        'next_full_mse', 'next_base_map_mse', 'next_hold_mse')


@lru_cache(None)
def calibration():
    rows = json.loads((ROOT / 'source_cal_r1.json').read_text())['rows']
    data = {}
    for r in rows:
        data.setdefault((r['idx'], r['type'], r['qp']), []).append([r[k] for k in KEYS])
    return {k: np.mean(v, 0) for k, v in data.items()}


@lru_cache(None)
def capacities(n):
    return np.array([
        int(nr.nrTBS({
            2: 'QPSK',
            4: '16QAM',
            6: '64QAM'
        }[q], 2, n, 1, r / 1024)) // 8 for q, r in MCS
    ])


@dataclass(frozen=True)
class Action:
    mode: str
    eta: float
    n1: int
    n2: int
    mcs: int
    mcs_detail: int | None
    caps: tuple
    idx: int
    qp: int
    cut: int
    cost: float
    hold_prob: float
    base_prob: float
    expected_re: float
    first_bler: float


class FBLProgressiveController:

    def __init__(self,
                 lambda_re=0.,
                 ewma_beta=.15,
                 gop_decay=.9,
                 sigma_floor=.1,
                 ablation_mode='full',
                 size=(256, 256),
                 tag_bits=16):
        if (ablation_mode not in ABLATIONS or not lambda_re >= 0 or not 0 < ewma_beta <= 1
                or not 0 <= gop_decay <= 1 or not sigma_floor > 0):
            raise ValueError('policy parameters')
        self.lambda_re = lambda_re
        self.beta = ewma_beta
        self.gop_decay = gop_decay
        self.floor = sigma_floor
        self.mode = ablation_mode
        self.area = math.prod(size) / 65536
        self.header = {0: 2, 4: 3, 8: 3, 16: 4}[tag_bits]
        self.alpha_R = np.ones(3)
        self.alpha_D = np.ones(2)
        self.last = self.mu = None
        self.process = 0.
        self.var = self.floor**2
        self.last_pilot = 0.

    @property
    def sigma(self):
        return math.sqrt(self.var)

    def observe(self, delayed_db, pilot_var=0., k1=1):
        """pilot_var in dB². One new delayed observation per frame."""
        if pilot_var < 0 or k1 < 0 or not np.isfinite(delayed_db): raise ValueError('observation')
        if self.last is not None and self.mode != 'no_var_tracking':
            innovation = (delayed_db - self.last)**2
            self.process = (1 - self.beta) * self.process + self.beta * max(
                0., innovation - pilot_var - self.last_pilot)
        self.last = delayed_db
        self.last_pilot = pilot_var
        gain = self.var / (self.var + pilot_var)
        self.mu = delayed_db if self.mu is None else self.mu + gain * (delayed_db - self.mu)
        self.var = self.floor**2 + pilot_var + k1 * self.process
        return self.mu, self.sigma

    def feedback(self, action, ack):
        """Moment match the first CRC event and adapt next-step innovation power."""
        if self.mode == 'no_ack_posterior': return
        g = self.mu + self.sigma * X
        sinr = np.exp(DB * (g - offsets()[action.mcs, 0]))
        c = 2 * np.log1p(sinr) / LN2
        v = 2 * (1 - (1 + sinr)**-2) / LN2**2
        z = (action.n1 * c - action.caps[0] * 8) / np.sqrt(action.n1 * v)
        logw = np.log(W) + log_ndtr(z if ack else -z)
        w = np.exp(logw - logsumexp(logw))
        post = w @ g
        shift = (post - self.mu)**2
        self.mu = float(post)
        if self.mode != 'no_var_tracking':
            shock = self.beta * shift
            self.process += shock
            self.var = max(self.floor**2, float(w @ (g - post)**2) + shock)

    def update_source(self, idx, qp, packet_lengths, full_mse, base_map_mse, cut=1, idr=False):
        """Lengths include framing. Supply only locally reconstructed RGB8 errors."""
        if self.mode == 'no_online_alpha': return
        qs, table = self.table(idx, 'I' + str(cut or 1) if idr else 'P')
        y = np.array([np.interp(qp, qs, a) for a in table.T])
        sl = slice(0, 1) if len(packet_lengths) == 1 else slice(1, 3)
        self.alpha_R[sl] += self.beta * (np.array(packet_lengths) / y[:3][sl] - self.alpha_R[sl])
        for j, d in enumerate((full_mse, base_map_mse)):
            if d is not None:
                self.alpha_D[j] += self.beta * (d / y[3 + j] - self.alpha_D[j])

    def table(self, idx, kind):
        rows = calibration()
        qs = sorted(q for i, t, q in rows if i == idx and t == kind)
        table = np.stack([rows[idx, kind, q] for q in qs])
        table[:, :3] = (table[:, :3] - 4) * self.area + self.header
        return qs, table

    def select(self, hold_mse, remaining, n_data=1008, idr=False, n_pilot=0):
        if self.mu is None: raise ValueError('observe first')
        if remaining < 0 or hold_mse < 0 or n_data < 8 or n_pilot < 0:
            raise ValueError('invalid budget or source')
        g = self.mu + self.sigma * X
        phi = sum(self.gop_decay**i for i in range(remaining)) if self.mode != 'myopic_r0' else 0
        candidates = [('G0', 1.)]
        if self.mode != 'two_mode_only': candidates.extend(('IR', e) for e in (.67, .75, .8))
        candidates.extend(
            ('PLH', e) for e in ((.57, ) if self.mode == 'fixed_eta_57' else (.50, .57, .67, .75)))
        best = None
        for mode, eta in candidates:
            n1 = round(n_data * eta)
            n2 = n_data - n1
            caps = capacities(n1)
            e = ppv(g, 8 * caps[:, None], n1, offsets()[:, 0, None])
            e1 = e @ W
            if mode == 'PLH':
                c2 = capacities(n2)
                ed = ppv(g, 8 * c2[:, None], n2, offsets()[:, 0, None])
                base = ((1 - e) * W) @ ed.T
                hold = e1[:, None]
                used = n1 + (1 - hold) * n2
            else:
                hold = e1
                if mode == 'IR':
                    hold = np.minimum(e, ppv(g, 8 * caps[:, None], n_data,
                                             offsets()[:, 1, None])) @ W
                hold = hold[:, None]
                base = np.zeros_like(hold)
                used = n1 + e1[:, None] * n2
            for cut in ((1, 2, 3) if idr and mode == 'PLH' else (1, )):
                for idx in range(4):
                    qs, y = self.table(idx, 'I' + str(cut) if idr else 'P')
                    lengths = y[:, :3] * self.alpha_R
                    valid = (caps[:, None, None] >= lengths[:, 0])
                    if mode == 'PLH':
                        valid = (caps[:, None, None] >= lengths[:, 1]) & (c2[None, :, None]
                                                                          >= lengths[:, 2])
                    df, db = np.log(np.maximum(1e-12, y[:, 3:5] * self.alpha_D)).T
                    dh = math.log(max(1e-12, hold_mse))
                    future = np.maximum(0, np.log(y[:, 7:9] / y[:, 6:7]))
                    cost = (df + (hold[..., None] * (dh - df + phi * future[:, 1])) +
                            base[..., None] * (db - df + phi * future[:, 0]) + self.lambda_re *
                            (used[..., None] + n_pilot) / (n_data + n_pilot))
                    cost = np.where(valid, cost, np.inf)
                    i, j, k = np.unravel_index(cost.argmin(), cost.shape)
                    val = float(cost[i, j, k])
                    if not np.isfinite(val) or best and val >= best.cost: continue
                    pair = mode == 'PLH'
                    best = Action(mode, n1 / n_data, n1, n2, int(i),
                                  int(j) if pair else None, (int(caps[i]), int(c2[j])) if pair else
                                  (int(caps[i]), ), idx, qs[k], cut if pair else 0, val,
                                  float(hold[i, 0]), float(base[i, j]), float(used[i, 0] + n_pilot),
                                  float(e1[i]))
        if best is None: raise ValueError('no calibrated source fits grant')
        return best
