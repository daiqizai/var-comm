"""Generate packet-only event measurements. No sampling of channel outcomes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scipy

import codec as co
from data import ROOT, CFG, sha, manifest, audio, fit_lpc, window
from lossless import both

OUT = ROOT/'results'
METRICS = ['loss_B','wave_nmse','envelope_nmse','peak_rel_error','onset_ms','nll_X_B','nll_U_B']
EVENTS = ['only1','only2','both']


def write_csv(name, rows):
    with (OUT/name).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert (OUT/name).stat().st_size < 1500000


def write_json(name, obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n')


def logloss(x,q):
    p = np.where(x==1,q,1-q)
    assert np.all(p>0)
    cost = -np.log2(p)/8
    return cost.sum(),cost[co.ORDER[:1536]].sum()


def nmse(a,b):
    return np.sum((a-b)**2)/np.sum(a*a)


def onset(e):
    return np.argmax(e>=CFG['onset_fraction']*e.max()) if e.max()>0 else len(e)


def measures(c,x,q,y):
    lx,lu = logloss(x,q)
    e,h = [co.ENERGY(z.reshape(-1,16)) for z in (c.x,y)]
    peak = abs(c.x).max()
    return [lx+2*lu,nmse(c.x,y),nmse(e,h),abs(abs(y).max()-peak)/peak,
            abs(int(onset(e))-int(onset(h))),lx,lu]


def hashes(files):
    return {p.name:sha(p.read_bytes()) for p in files}


def inputs():
    return [ROOT/'configs/dev.json',*(ROOT/'scripts'/f'{n}.py' for n in
                                     ('data','codec','lossless','evaluate'))]


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-dir',type=Path,required=True)
    root = parser.parse_args().local_dir.resolve()
    clips = manifest(root)
    start_hashes = hashes(inputs())
    train_meta = [c for c in clips if c['role']=='dev_train']
    train_audio = [audio(root,c) for c in train_meta]
    filt = fit_lpc(train_audio)
    train = [window(c,x,filt) for c,x in zip(train_meta,train_audio)]
    del train_audio
    cal = [window(c,audio(root,c),filt) for c in clips if c['role']=='dev_cal']
    rx = co.Receiver(filt,train)
    rx.fit_probabilities(train,cal)
    co.check_packets(rx,train[0])
    decode_from_packets = rx.decode_from_packets
    print('Train/cal frozen, packet tests passed.',flush=True)
    auxiliary = []
    for clip in [*train,*cal]:
        c = clip.info
        auxiliary.append(dict(clip=clips.index(c),role=c["role"],src_file=c["src_file"],
                              category=c["category"],start_sample=clip.start,
                              **both(co.target(co.normalized(clip.v))[co.ORDER])))
    write_csv("train_cal_lossless.csv",auxiliary)
    audit,events = [],[]
    for i,c in enumerate(clips):
        if c['role']!='dev_eval':
            continue
        clip = window(c,audio(root,c),filt)
        bits = co.target(co.normalized(clip.v))
        entry = dict(clip=i,cohort=c['cohort'],src_file=c['src_file'],category=c['category'])
        audit.append(dict(**entry,start_sample=clip.start,**both(bits[co.ORDER])))
        for mode in co.MODES:
            pair = co.send(clip.v,mode,rx.beta)
            assert all(type(p) is bytes and len(p)==256 for p in pair)
            for name,received in zip(EVENTS,co.receptions(pair)):
                q,y = decode_from_packets(*received)
                assert np.isfinite(y).all() and np.all((q>=0)&(q<=1))
                if mode not in (co.CAUSAL,co.BLOCK,co.MDCT,co.MDSQ):
                    obs = co.partial(co.parse(*received)[2],mode,rx.beta)
                    mask = obs>=0
                    assert np.array_equal(obs[mask],bits[mask]) and np.array_equal(q[mask],bits[mask])
                    if mode in (co.CL,co.CH,co.AL,co.AH,co.EL,co.EH):
                        expected = (2304 if mode in (co.CL,co.AL,co.EL) else 3648) if name=='both' else 1920
                        assert mask.sum()==expected
                vals = measures(clip,bits,q,y)
                assert np.isfinite(vals).all()
                events.append(dict(clip=i,mode=mode,event=name,**dict(zip(METRICS,vals))))
    assert len(events)==96*len(co.MODES)*3 and hashes(inputs())==start_hashes
    write_csv('clip_lossless.csv',audit)
    write_csv('packet_events.csv',events)
    write_json('execution.json',dict(
        experiment=CFG['experiment'],manifest_sha256=CFG['manifest_sha256'],
        versions=dict(numpy=np.__version__,scipy=scipy.__version__),
        dev_clips_by_role=[len(train),len(cal),len(audit)],verified_wav_sha256_count=len(clips),
        fold4_decodes=len(events),fold4_single_decodes=len(events)*2//3,
        packet_bytes=[256,256],modes={**co.FIXED,co.CL:'Classical_L',co.CH:'Classical_H',
                                     co.AL:'Learned_L',co.AH:'Learned_H',
                                     co.EL:'CausalTemplate_L',co.EH:'CausalTemplate_H'},
        checks=['MDCT perfect reconstruction before quantization','CRC/header/payload corruption',
                'path order and missing input','W/F/V counts','known bits exact','strong central exact',
                'lossless round trips','stable and reversible LPC'],
        lpc_coefficients=(-filt[1:]).tolist(),rank_coefficients=rx.beta.tolist(),
        wiener={str(k):v.tolist() for k,v in rx.wiener.items()},
        temperatures={f'{k[0]}_{k[1]}':v for k,v in rx.temperature.items()},
        input_sha256=start_hashes,output_sha256=hashes([OUT/'clip_lossless.csv',OUT/'packet_events.csv',OUT/'train_cal_lossless.csv'])))
    print('Completed',len(events),'packet decodes.',flush=True)


if __name__=='__main__':
    main()
