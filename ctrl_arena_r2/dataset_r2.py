"""Frozen R2 splits. Sequence IDs are qualified by dataset (e.g. Xiph and DAVIS bus)."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from fetch_xiph_r2 import EXTRA, URL

import os
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
META_DIR = REPO / 'upstream/ref/data'
if not META_DIR.exists():
    META_DIR = HERE.parents[1] / 'analysis/dir2_causal_video_binning_20261207/data'
REF = Path(os.getenv('S2_DATA_DIR', HERE.parents[1] / 'analysis/dir2_causal_video_binning_20261207/data'))
R1_META = REPO / 'upstream/r1/arena_r1/data'
if not R1_META.exists():
    R1_META = HERE.parents[1] / 's2_plh_r1_flagship_20261216/arena_r1/data'
R1 = Path(os.getenv('S2_R1_DATA_DIR', HERE.parents[1] / 's2_plh_r1_flagship_20261216/arena_r1/data'))
HD = list(json.loads((R1_META/'hd720_manifest.json').read_text()))
V1 = 'foreman bus city coastguard harbour mobile soccer crew football hall_monitor'.split()
XIPH = V1 + EXTRA
TEST = ('xiph30','davis30','hd720')
SPECS = dict(fit=(14,14),cal=(14,14),xiph30=(120,30),davis30=(14,14),hd720=(48,24))
META = {src:json.loads((META_DIR/(src+'.json')).read_text()) for src in ('davis','davisdev')}


def select(src,part,count):
    rows = [r for r in META[src]['sequences'] if r['split']==part][:count]
    assert len(rows)==count
    return {r['name']:(src,r) for r in rows}


fit = select('davis','fit',40)
cal = select('davis','cal',20)
test = select('davis','test',15)
external = select('davisdev','external',15)
DAVIS = fit | cal | test | external
SETS = dict(fit=list(fit),cal=list(cal),xiph30=XIPH,davis30=list(test)+list(external),hd720=HD)
assert len(DAVIS)==90 and len(set(XIPH))==30 and len(set(HD))==12


def names(split):
    return SETS[split].copy()


def location(split,name):
    if name not in SETS[split]:
        raise ValueError((split,name))
    return HERE/'data'/split/(name+('.npy' if split=='hd720' else '.npz'))


def frames(split,name):
    path = location(split,name)
    t,_ = SPECS[split]
    if split=='hd720':
        rgb = np.load(path,mmap_mode='r')
        assert rgb.shape==(t,720,1280,3)
    else:
        with np.load(path) as f:
            rgb = f['frames']
        assert rgb.shape==(t,256,256,3)
    assert rgb.dtype==np.uint8
    return rgb


def load(split):
    for name in names(split):
        yield name,frames(split,name)


def frame_info(split,name,t,idr=None):
    """Pass actual IDR status to distinguish forced refresh from scheduled GOP position."""
    location(split,name)
    count,gop = SPECS[split]
    if not 0<=t<count:
        raise IndexError(t)
    scheduled = t%gop==0
    return dict(sequence_id=f'{split}/{name}',t=t,gop_index=t//gop,position=t%gop,
                scheduled_idr=scheduled,frame_type='I' if (scheduled if idr is None else idr) else 'P')


def prepare():
    rows = []
    thumbnails = []
    hd = json.loads((R1_META/'hd720_manifest.json').read_text())
    old = json.loads((R1_META/'checksums.json').read_text())
    for split,seqs in SETS.items():
        for name in seqs:
            path = location(split,name)
            path.parent.mkdir(exist_ok=True,parents=True)
            meta = {}
            if split=='xiph30':
                src = R1/'xiph120'/path.name if name in V1 else None
                meta.update(v1_subset=name in V1,heldout_20=name in EXTRA,url=URL+name+'_cif.y4m')
            elif split=='hd720':
                src = REF/'hd720'/path.name
                if not src.exists():
                    src = R1/'hd720_extra'/path.name
                meta.update(url=hd[name]['source'])
            else:
                source,r = DAVIS[name]
                src = REF/source/path.name
                meta.update(origin=source,source_split=r['split'],files=r['files'])
                assert len(r['files'])==14 and all(int(Path(f).stem)==r['offset']+i for i,f in enumerate(r['files']))
            if src is not None:
                if not path.is_symlink() and not path.exists():
                    path.symlink_to(src)
                assert path.samefile(src)
            a = frames(split,name)
            digest = sha256(path.read_bytes()).hexdigest()
            if split=='xiph30':
                thumbnails.append(a[::10].reshape(12,16,16,16,16,3).mean((2,4)))
                if name in V1:
                    assert old['xiph120/'+name]==digest
                with np.load(path) as f:
                    meta['source_sha256'] = str(f['source_checksum'][0])
                prefix = REF/'xiph'/path.name
                if prefix.exists():
                    with np.load(prefix) as f:
                        assert np.array_equal(a[:14],f['frames']), name
                    meta['prefix14_equal'] = True
            if split=='hd720':
                assert digest==hd[name]['decoded_sha256']
            t,gop = SPECS[split]
            rows.append(dict(split=split,name=name,path=str(path.relative_to(HERE)),shape=a.shape,
                             dtype=str(a.dtype),gop=gop,i_frames=t//gop,p_frames=t-t//gop,
                             sha256=digest,sha256_rgb=sha256(a).hexdigest(),**meta))
    assert len({r['sha256_rgb'] for r in rows})==len(rows)==132
    # A difference in container metadata alone cannot pass this check.
    distance,i,j = min((float(np.mean((x-y)**2)**.5),i,j)
                       for i,x in enumerate(thumbnails) for j,y in enumerate(thumbnails[:i]))
    assert distance>0
    manifest = dict(xiph_pair_check=dict(method='RGB RMSE on 16x16 area averages every 10 frames',
                                         pairs=435,minimum=distance,closest=[XIPH[i],XIPH[j]]),
                    counts={s:len(v) for s,v in SETS.items()},test_sequences=72,
                    test_frames=sum(len(SETS[s])*SPECS[s][0] for s in TEST),
                    sequences=rows)
    (HERE/'corpus_manifest_r2.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    prepare()
