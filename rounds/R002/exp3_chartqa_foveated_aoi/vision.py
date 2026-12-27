"""Manifest validation and content-addressed CPU RapidOCR measurements."""
import argparse
import hashlib
import json
import os
import re
from functools import lru_cache
from importlib.metadata import version
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import rapidocr_onnxruntime as rapid

cv2.setNumThreads(1)
CONFIG = dict(intra_op_num_threads=1, inter_op_num_threads=1, det_limit_side_len=384,
              det_limit_type="min")
ENGINE = None


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def dumps(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def save(path, data):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(data, encoding='utf8')
    tmp.replace(path)


@lru_cache(None)
def identity():
    root = Path(rapid.__file__).parent
    return dict(config=CONFIG, models={p.name: digest(p.read_bytes()) for p in
                                      [root/'config.yaml', *(root/'models').glob('*.onnx')]},
                rapid=version('rapidocr-onnxruntime'), ort=version('onnxruntime'),
                opencv=cv2.__version__, numpy=np.__version__)


def inputs(manifest):
    data = json.loads(manifest.read_bytes())
    if data['experiment'] != 'R002-EXP3' or data['csv_paths_included'] is not False:
        raise ValueError("Expected stripped EXP3 development manifest")
    groups, roles, ids = {}, {}, set()
    for q in data['questions']:
        if (set(q) != set('label png_relpath png_sha256 qa_id query role table_cluster_id'.split())
                or q['role'] not in ('dev_cal', 'dev_eval') or q['qa_id'] in ids
                or not re.fullmatch(r'(val|test)/png/[^/]+\.png', q['png_relpath'])
                or not re.fullmatch('[a-f0-9]{64}', q['png_sha256'])):
            raise ValueError("Unexpected development row")
        ids.add(q['qa_id'])
        for key in (q['png_sha256'], q['table_cluster_id']):
            if roles.setdefault(key, q['role']) != q['role']:
                raise ValueError("Cross-split leakage")
        groups.setdefault(q['png_sha256'], []).append(q)
    if len(ids) != data['n_questions'] or len({q['table_cluster_id'] for q in data['questions']}) != data['n_table_clusters']:
        raise ValueError("Incomplete manifest")
    return sorted(groups.values(), key=lambda g: (g[0]['role'], g[0]['png_sha256']))


def original(root, row):
    path = root / row['png_relpath']
    if any(p.is_symlink() for p in (path, path.parent, path.parent.parent)):
        raise ValueError("Symlink in PNG path")
    blob = path.read_bytes()
    if digest(blob) != row['png_sha256'] or not blob.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError("Invalid PNG or digest")
    return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)


def measure(cache, im):
    """Only the pixels of the actual input frame determine the cache key."""
    global ENGINE
    key = digest(dumps([identity(), im.shape]).encode() + im.tobytes())
    path = cache / (key + '.json')
    if path.exists():
        return json.loads(path.read_bytes())
    if ENGINE is None:
        ENGINE = rapid.RapidOCR(**CONFIG)
    # A fixed CPU upsampling rule for tiny decoded images, including crops.
    scale = max(1., 340 / min(im.shape[:2]))
    frame = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale>1 else im
    raw, _ = ENGINE(frame)
    h, w = frame.shape[:2]
    boxes = []
    for quad, word, confidence in raw or []:
        x, y = np.mean(quad, axis=0) / [w, h]
        if word.strip():
            boxes.append([float(x), float(y), word.strip(), float(confidence)])
    save(path, dumps(boxes))
    return boxes


def arguments():
    parser = argparse.ArgumentParser()
    for name in ['manifest','png_root','out_dir','summary_out']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--eval_only', action='store_true')
    parser.add_argument('--cal_file', type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Set CUDA_VISIBLE_DEVICES to the empty string")
    if args.eval_only != bool(args.cal_file):
        parser.error("Use --eval_only together with --cal_file")
    (args.out_dir/'cache').mkdir(exist_ok=True, parents=True)
    return args


def warm(job):
    args, row = job
    return len(measure(args.out_dir/'cache', original(args.png_root, row)))


if __name__ == '__main__':
    args = arguments()
    groups = inputs(args.manifest)
    print(identity(), len(groups), flush=True)
    with Pool(args.workers) as pool:
        for i, n in enumerate(pool.imap_unordered(warm, ((args,g[0]) for g in groups)),1):
            if i % 50 == 0 or i == len(groups):
                print(i, 'originals measured', flush=True)
