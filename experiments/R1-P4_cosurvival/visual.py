"""Isolated FUNSD preprocessing and frozen GPU feature extraction."""
import os
from pathlib import Path
import json
import time
import hashlib
import io
import itertools
import subprocess

ROOT = Path(__file__).resolve().parent
BASE = Path('$SEMCOM_DATA_ROOT')
CACHE = BASE / 'code/.semcom_lead_cache'
DATA = CACHE / 'external_datasets'
MODEL = BASE / 'external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base'
os.environ.update(CUDA_VISIBLE_DEVICES='1', TMPDIR=str(CACHE/'tmp'),
                  MPLCONFIGDIR=str(ROOT/'.mpl'), HF_HOME=str(ROOT/'.hf'),
                  HF_HUB_OFFLINE='1', CUDA_CACHE_DISABLE='1',
                  OMP_NUM_THREADS='3', MKL_NUM_THREADS='3', OPENBLAS_NUM_THREADS='2')
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

SEED = 41603


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ranked(ids):
    return sorted(ids, key=lambda k: hashlib.sha256(f'{SEED}/{k}'.encode()).digest())


def entities(row, size):
    spans = []
    prev = 0
    for tag, box, word in zip(row['ner_tags'], row['bboxes'], row['words'], strict=True):
        if tag:
            role = (tag+1)//2
            if tag % 2 or prev != role:
                spans.append((role, [], []))
            spans[-1][1].append(box)
            spans[-1][2].append(word)
            prev = role
        else:
            prev = 0
    for role, boxes, words in spans:
        a = np.array(boxes)
        b = np.clip(np.r_[a.min(0)[:2], a.max(0)[2:]]/1000., 0, 1)
        p = np.rint(b*np.tile(size, 2)).astype(int)
        if (p[2:] > p[:2]).all():
            yield role, b.tolist(), p.tolist(), ' '.join(words)


def separate(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def episodes(ent):
    # Nearest right/below box by edge distance, center distance breaks ties.
    boxes = [x[2] for x in ent]
    pairs = []
    for i, (role, _, a, _) in enumerate(ent):
        if role != 2:
            continue
        candidates = []
        for j, (other, _, b, _) in enumerate(ent):
            if other != 3 or not (b[0] >= a[2] or b[1] >= a[3]):
                continue
            dist = sum(max(0, b[t]-a[t+2], a[t]-b[t+2])**2 for t in (0, 1))
            center = sum((a[t]+a[t+2]-b[t]-b[t+2])**2 for t in (0, 1))
            candidates.append((dist, center, j))
        if candidates:
            pairs.append((i, min(candidates)[2]))
    out = []
    for (q, a), (r, b) in itertools.combinations(pairs, 2):
        ep = [q, a, b, r]  # checkerboard roles, natural horizontal binding
        if all(separate(boxes[i], boxes[j]) for i,j in itertools.combinations(ep, 2)):
            assert len(set(ep)) == 4
            out.append(ep)
    return out, pairs


def model_load():
    import torch
    import timm
    from safetensors.torch import load_file
    net = timm.create_model('vit_base_patch14_reg4_dinov2', pretrained=False,
                            num_classes=0, img_size=224)
    assert net.no_embed_class and net.num_prefix_tokens == 5
    src = load_file(str(MODEL/'model.safetensors'))
    pos = src.pop('embeddings.position_embeddings')
    patch = pos[:, 1:].reshape(1,37,37,768).permute(0,3,1,2)
    patch = torch.nn.functional.interpolate(patch, (16,16), mode='bicubic',
                                             align_corners=False, antialias=True)
    dst = {'cls_token': src.pop('embeddings.cls_token')+pos[:, :1],
           'reg_token': src.pop('embeddings.register_tokens'),
           'pos_embed': patch.flatten(2).transpose(1,2)}
    for suffix in ('weight','bias'):
        dst['patch_embed.proj.'+suffix] = src.pop('embeddings.patch_embeddings.projection.'+suffix)
        dst['norm.'+suffix] = src.pop('layernorm.'+suffix)
        for i in range(12):
            u, v = f'encoder.layer.{i}.', f'blocks.{i}.'
            dst[v+'attn.qkv.'+suffix] = torch.cat([
                src.pop(u+'attention.attention.'+x+'.'+suffix) for x in ('query','key','value')])
            for k in ('norm1','norm2','mlp.fc1','mlp.fc2','attn.proj'):
                old = 'attention.output.dense' if k == 'attn.proj' else k
                dst[v+k+'.'+suffix] = src.pop(u+old+'.'+suffix)
            if suffix == 'weight':
                for j in (1,2):
                    dst[v+f'ls{j}.gamma'] = src.pop(u+f'layer_scale{j}.lambda1')
    assert list(src) == ['embeddings.mask_token']
    status = net.load_state_dict(dst, strict=True)
    print(status, flush=True)
    return net.eval().requires_grad_(False), str(status)


def extract(split='dev'):
    start = time.monotonic()
    path = DATA/'funsd/train.parquet'
    rows = pq.read_table(path).to_pylist()
    ids = ranked([r['id'] for r in rows])
    assert len(set(ids)) == len(ids) == 149
    if split == 'dev':
        fit, test = ids[:100], ids[100:]
    else:  # only reachable in a separately authorized confirmation run
        fit = ids[:100]
        more = pq.read_table(DATA/'funsd/test.parquet').to_pylist()
        for r in more:
            r['id'] = 'confirm-'+r['id']
        test = [r['id'] for r in more]
        rows = [r for r in rows if r['id'] in fit]+more
    assert not set(fit).intersection(test)
    save(f'funsd_{split}_split.json', dict(fit=fit, evaluation=test))
    docs, crops = {}, []
    for r in rows:
        im = Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')
        ent = list(entities(r, im.size))
        ep, pairs = episodes(ent)
        n = len(crops)
        docs[r['id']] = dict(index=list(range(n,n+len(ent))), boxes=[e[1] for e in ent],
                             roles=[e[0] for e in ent], episodes=ep, pairs=pairs)
        if r['id'] in ('0','1','2'):
            print(r['id'], [(ent[q][3][:25], ent[a][3][:25]) for q,a in pairs[:6]])
        crops.extend(im.crop(e[2]) for e in ent)
    print('docs, crops, episodes',len(docs),len(crops),sum(len(d['episodes']) for d in docs.values()), flush=True)
    import torch
    import timm
    net, status = model_load()
    check = subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=name,memory.free,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True).strip()
    print(check, flush=True)
    assert int(check.split(',')[1]) > 12288
    assert int(check.split(',')[2]) == 0, 'GPU 1 busy at preflight'
    gpu = time.monotonic()
    torch.cuda.set_per_process_memory_fraction(0.10, 0)
    net.cuda()
    mean = torch.tensor([.485,.456,.406],device='cuda')
    std = torch.tensor([.229,.224,.225],device='cuda')
    feat = []
    with torch.inference_mode():
        for i in range(0,len(crops),32):
            batch = np.stack([np.asarray(c.resize((224,224), Image.Resampling.BICUBIC))
                              for c in crops[i:i+32]])
            x = (torch.from_numpy(batch).cuda()/255.-mean)/std
            y = net.forward_features(x.permute(0,3,1,2).contiguous())
            assert y.shape[1:] == (261,768)
            feat.append(((y[:,0]+y[:,5:].mean(1))/2).cpu().numpy())
    elapsed = time.monotonic()-gpu
    peak = torch.cuda.max_memory_reserved()/2**20
    assert peak < 12288
    f = np.concatenate(feat)
    assert np.isfinite(f).all() and f.shape == (len(crops),768)
    np.save('frozen.npy', f)
    save('forms.json', docs)
    audit = dict(gpu_seconds=elapsed, peak_reserved_MiB=peak, gpu_check=check,
                 peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                 model_sha256=digest(MODEL/'model.safetensors'), train_sha256=digest(path),
                 timm=timm.__version__, torch=torch.__version__, strict_load=status,
                 feature_sha256=digest('frozen.npy'), feature_shape=list(f.shape),
                 extract_seconds=time.monotonic()-start, split=split)
    save('extraction.json',audit)
    print(audit)


if __name__ == '__main__':
    extract()
