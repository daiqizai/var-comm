"""Allowlist individual manifests and only validated speaker-specific WAV paths."""
import json
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np
import views

BASE = Path('$SEMCOM_CACHE_DIR/external_datasets')
TRAIN = BASE/'clinc150/clinc150_train_clean.json'
DEV = BASE/'clinc150/clinc150_dev_val_clean.json'
TEST = BASE/'clinc150/clinc150_confirm_test_clean.json'
MAN = BASE/'fsdd/fsdd_dev_4spk_manifest.json'
SEALED = BASE/'fsdd/fsdd_holdout_2spk_manifest.json'
WAV = BASE/'fsdd/free-spoken-digit-dataset-master/recordings'
SPEAKERS = ['george','jackson','lucas','nicolas']


class Inputs:
    def __init__(self, confirm=False):
        self.confirm = confirm
        self.allowed = {TEST, SEALED} if confirm else {TRAIN, DEV, MAN}
        self.audit = dict(files={}, wav_count=0, denied=[], confirm=confirm)
        sys.addaudithook(self.guard)

    def guard(self, event, args):
        if event != 'open' or not isinstance(args[0], (str,bytes)):
            return
        name = str(args[0]) if isinstance(args[0],str) else args[0].decode(errors='replace')
        if 'external_datasets' in name or name.lower().endswith('.wav') or any(
                s in name for s in ('clinc150_', 'fsdd_holdout','fsdd_dev_')):
            path = Path(name)
            if path not in self.allowed or path.resolve() != path:
                self.audit['denied'].append(name)
                raise PermissionError(name)
            if path.suffix == '.wav':
                self.audit['wav_count'] += 1

    def read(self, path, n):
        assert path in self.allowed
        data = path.read_bytes()
        self.audit['files'][path.name] = sha256(data).hexdigest()
        rows = json.loads(data)
        assert len(rows)==n
        return rows

    def speech(self):
        speakers = ['theo','yweweler'] if self.confirm else SPEAKERS
        rows = self.read(SEALED if self.confirm else MAN, len(speakers)*500)
        expected = {f'{d}_{s}_{i}.wav' for s in speakers for i in range(50) for d in range(10)}
        assert {r['file'] for r in rows} == expected
        for r in rows:
            assert r['speaker'] in speakers and r['file']==f"{r['digit']}_{r['speaker']}_{r['idx']}.wav"
        self.allowed.update(WAV/f for f in expected)
        features = [views.acoustic((WAV/r['file']).read_bytes(),r) for r in rows]
        return (np.array([r['file'] for r in rows]), np.array([r['speaker'] for r in rows]),
                np.array([r['digit'] for r in rows]), list(map(np.array,zip(*features))))
