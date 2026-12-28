"""Single-file train reader, entity crops, and time-limited offline frozen inference."""
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
LOCAL = HERE / '.local'
BASE = Path('$SEMCOM_DATA_ROOT')
TRAIN = BASE / 'code/.semcom_lead_cache/external_datasets/funsd/train.parquet'
MODEL = BASE / 'external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base'
GPU_UUID = 'GPU-857fb092-9a58-b25d-214a-45a1bc0d7421'
LOCAL.mkdir(exist_ok=True)
os.chdir(HERE)
os.environ.update(CUDA_VISIBLE_DEVICES='3', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONDONTWRITEBYTECODE='1',
                  HF_HOME=str(LOCAL/'hf'), TMPDIR=str(LOCAL), CUDA_CACHE_PATH=str(LOCAL/'cuda'),
                  XDG_CACHE_HOME=str(LOCAL), MPLCONFIGDIR=str(LOCAL/'mpl'),
                  OMP_NUM_THREADS='3', MKL_NUM_THREADS='3', OPENBLAS_NUM_THREADS='2')
opens = []


def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0])
        if p.lower().endswith('.parquet') or '/external_datasets/' in p:
            opens.append(p)
            if p != str(TRAIN):
                raise PermissionError('Non-training input blocked')


sys.addaudithook(guard)
import numpy as np
from PIL import Image


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.tolist())+'\n')


def monitor():
    # Directory events detect native opens too, without listing or opening other files.
    c = ctypes.CDLL(None, use_errno=True)
    fd = c.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0 or c.inotify_add_watch(fd, os.fsencode(TRAIN.parent), 0x20) < 0:
        raise OSError(ctypes.get_errno(), 'inotify unavailable')
    return fd


def finish_monitor(fd):
    files = {}
    while True:
        try:
            data = os.read(fd, 65536)
        except BlockingIOError:
            break
        i = 0
        while i < len(data):
            _, mask, _, size = struct.unpack_from('iIII', data, i)
            assert not mask & 0x4000
            name = data[i+16:i+16+size].split(b'\0')[0].decode()
            files[name] = files.get(name, 0) + 1
            i += 16 + size
    os.close(fd)
    return files


def regions(row, im):
    groups = []
    for word, box, t in zip(row['words'], row['bboxes'], row['ner_tags'], strict=True):
        label = ['other','header','question','answer'][(t+1)//2]
        if t in (0, 1, 3, 5) or not groups or groups[-1][0] != label:
            groups.append((label, [], []))
        groups[-1][1].append(word)
        groups[-1][2].append(box)
    valid = []
    for label, words, boxes in groups:
        a = np.array(boxes).clip(0, 1000)
        l, t = a[:, :2].min(0)
        r, b = a[:, 2:].max(0)
        text = ' '.join(' '.join(words).casefold().split())
        if r-l < 22 or b-t < 8 or len(text) < 2 or not any(map(str.isalnum, text)):
            continue
        box = np.rint(np.array([l,t,r,b]) * np.tile(im.size,2)/1000).astype(int)
        valid.append(dict(doc=int(row['id']), tag=label, text=text, box=box,
                          xywh=np.array([(l+r)/2,(t+b)/2,r-l,b-t])/1000))
    # Greedy farthest-point traversal, starting with the median-area entity.
    area = np.array([e['xywh'][2:].prod() for e in valid])
    first = np.argsort(area, kind='stable')[len(valid)//2]
    points = np.array([e['xywh'][:2] for e in valid])
    chosen = []
    k = first
    while len(chosen) < 16:
        chosen.append(k)
        d = np.linalg.norm(points[:,None]-points[chosen], axis=2).min(1)
        d[chosen] = -1
        k = d.argmax()
        if d[k] < .035:
            break
    return [valid[i] for i in chosen]


def prepare():
    import pyarrow.parquet as pq
    blob = TRAIN.read_bytes()
    parquet = pq.ParquetFile(io.BytesIO(blob))
    names = json.loads(parquet.schema_arrow.metadata[b'huggingface'])['info']['features']['ner_tags']['feature']['names']
    assert names == ['O','B-HEADER','I-HEADER','B-QUESTION','I-QUESTION','B-ANSWER','I-ANSWER']
    rows = sorted(parquet.read().to_pylist(), key=lambda r:int(r['id']))
    assert len(rows) == len({int(r['id']) for r in rows}) == len({r['image']['path'] for r in rows}) == 149
    meta, crops = [], []
    rng = np.random.default_rng(143)
    for row in rows:
        im = Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB')
        entities = regions(row, im)
        for i, e in enumerate(entities):
            l,t,r,b = e['box']
            w,h = r-l,b-t
            clean = im.crop((l,t,r,b))
            dx,dy = max(24,w//2),max(32,h)
            outer = (max(0,l-dx),max(0,t-dy),min(im.width,r+dx),min(im.height,b+dy))
            ctx = im.crop(outer)
            ctx.paste('white',(l-outer[0],t-outer[1],r-outer[0],b-outer[1]))
            e['offset'] = len(crops)
            crops.extend([clean,ctx])
            e['fallback'] = -1
            if i < 4:
                cost = []
                for j, f in enumerate(entities):
                    x,y,u,v = f['box']
                    if x >= r or y >= b or u <= l or v <= t:
                        a, z = e['xywh'], f['xywh']
                        cost.append((np.linalg.norm(a[:2]-z[:2]) +
                                     .23*np.abs(np.log(a[2:]/z[2:])).sum(),j))
                if cost:
                    e['fallback'] = len(meta)+min(cost)[1]
                    tiny = clean.convert('L').resize((max(3,w//5),max(2,h//5)), Image.Resampling.BOX)
                    noisy = np.asarray(tiny)+rng.normal(0,12,(tiny.height,tiny.width))
                    crops.append(Image.fromarray(noisy.clip(0,255).astype('uint8')).convert('RGB'))
        assert any(e['fallback'] >= 0 for e in entities), row['id']
        meta.extend(entities)
    images = np.lib.format.open_memmap(LOCAL/'pixels.npy', mode='w+', dtype='uint8',
                                       shape=(len(crops),224,224,3))
    for i, im in enumerate(crops):
        images[i] = im.resize((224,224), Image.Resampling.BICUBIC)
    del images
    dump(LOCAL/'meta.json', meta)
    return dict(train_sha256=hashlib.sha256(blob).hexdigest(), n_crops=len(crops),
                n_regions=len(meta), n_targets=sum(e['fallback']>=0 for e in meta))


def gpu():
    import torch
    # Frozen Python lacks MarkupSafe on sys.path. Only its pure-Python fallback is used.
    sys.path.append(str(BASE/'var_comm_runtime_20261010/assets/frozen_namespace_v1/VAR_COMM/outputs/PRIOR-AWARE-UEP-20261004-V1/ldpc_environment/lib/python3.11/site-packages'))
    import transformers
    from transformers import Dinov2WithRegistersModel
    start = time.monotonic()
    assert torch.cuda.device_count() == 1
    prop = torch.cuda.get_device_properties(0)
    assert str(prop.uuid).removeprefix('GPU-') == GPU_UUID[4:], str(prop.uuid)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net,info = Dinov2WithRegistersModel.from_pretrained(str(MODEL), local_files_only=True,
                                                       output_loading_info=True)
    assert not any(info.values()), info
    net.eval().requires_grad_(False).cuda()
    a = np.load(LOCAL/'pixels.npy', mmap_mode='c')
    mu = torch.tensor([.485,.456,.406],device='cuda')
    sd = torch.tensor([.229,.224,.225],device='cuda')
    parts = []
    with torch.inference_mode():
        for i in range(0,len(a),96):
            v = torch.from_numpy(a[i:i+96]).cuda().float()
            v = ((v/255-mu)/sd).permute(0,3,1,2)
            parts.append(net(pixel_values=v).last_hidden_state[:,0].cpu().numpy())
    raw = np.concatenate(parts)
    assert raw.shape == (len(a),768) and np.isfinite(raw).all()
    np.savez(LOCAL/'features.npz', raw=raw, unit=raw/np.linalg.norm(raw,axis=1,keepdims=True))
    torch.cuda.synchronize()
    dump(LOCAL/'gpu.json',dict(device=prop.name, uuid=GPU_UUID, CUDA_VISIBLE_DEVICES='3',
         torch=torch.__version__,transformers=transformers.__version__, model=str(MODEL),
         seconds=time.monotonic()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
         missing_or_unexpected_weights=False,parquet_opens=opens))


def features():
    receipt = LOCAL/'receipt.json'
    hashes = dict(extraction=sha(__file__), model=sha(MODEL/'model.safetensors'),
                  protocol=sha('PROTOCOL.md'))
    if not receipt.exists():
        fd = monitor()
        manifest = prepare()
        print('Training inputs prepared',manifest,flush=True)
        # Hard total ceiling includes worker startup and shutdown, even on failed attempts.
        log = LOCAL/'gpu_time.txt'
        prior = float(log.read_text()) if log.exists() else 0
        assert prior < 840
        start = time.monotonic()
        try:
            subprocess.run([sys.executable,'-B',__file__],check=True,timeout=870-prior)
        finally:
            total = prior + time.monotonic()-start
            log.write_text(str(total))
        events = finish_monitor(fd)
        assert opens == [str(TRAIN)] and not events.get('test.parquet')
        manifest.update(gpu=json.loads((LOCAL/'gpu.json').read_text()),gpu_worker_seconds=total,
                        python_dataset_opens=opens,inotify_opens=events,hashes=hashes,
                        features_sha256=sha(LOCAL/'features.npz'),metadata_sha256=sha(LOCAL/'meta.json'))
        dump(receipt,manifest)
        (LOCAL/'pixels.npy').unlink()
    m = json.loads(receipt.read_text())
    assert m['hashes']==hashes and m['features_sha256']==sha(LOCAL/'features.npz')
    assert m['metadata_sha256']==sha(LOCAL/'meta.json')
    return json.loads((LOCAL/'meta.json').read_text()), np.load(LOCAL/'features.npz')['unit'].astype(float), m


if __name__ == '__main__':
    gpu()
