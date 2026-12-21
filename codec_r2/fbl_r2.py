"""Optional R1 policy adapter. Keep the distortion tables in separate instances."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from neural_r1.fbl_controller import FBLProgressiveController, KEYS


@lru_cache(maxsize=3)
def calibration(use_lca=True, prog=False):
    name = 'source_cal_r2.json' if use_lca else 'source_cal_basemap_r2.json'
    if prog:
        name = 'source_cal_prog_r2.json'
    data = json.loads(Path(__file__).with_name(name).read_text())
    entries = {}
    for row in data['rows']:
        key = row['idx'], row['type'], row['qp']
        entries.setdefault(key, []).append([row[k] for k in KEYS])
    return {k: np.mean(v, axis=0) for k, v in entries.items()}


class R2Controller(FBLProgressiveController):

    def __init__(self, *args, use_lca=None, prog=False, **kwargs):
        super().__init__(*args, **kwargs)
        if prog and use_lca:
            raise ValueError('Prog and LCA use different calibration tables')
        self.prog = prog
        self.use_lca = not prog if use_lca is None else use_lca

    def table(self, idx, kind):
        rows = calibration(self.use_lca, self.prog)
        qs = sorted(q for i, t, q in rows if i == idx and t == kind)
        table = np.stack([rows[idx, kind, q] for q in qs])
        table[:, :3] = (table[:, :3] - 4) * self.area + self.header
        return qs, table
