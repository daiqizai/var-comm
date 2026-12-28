"""R21-EXP-P1-PILOT. Single use, offline, in the experiment directory."""
import os, sys, time, json, hashlib, signal, threading, traceback, tempfile, csv, io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parent
assert Path.cwd() == ROOT
tempfile.tempdir = str(ROOT)
BASE = Path('$SEMCOM_DATA_ROOT')
CACHE = BASE/'code/.semcom_lead_cache'
MODEL = CACHE/'models/encodec_24khz'
MAN = BASE/'code/var-comm-semcom-lead-20261227/rounds/R21/manifests/librispeech_r21_dev32spk_manifest.json'
assert sys.executable == str(BASE/'var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python')
for name, sub in [('PYTHONPATH','py_overlay_r19'),('TMPDIR','tmp'),('HF_HOME','hf'),('MPLCONFIGDIR','mpl')]:
    assert os.environ[name] == str(CACHE/sub)
assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', CUDA_CACHE_DISABLE='1')
import numpy as np
from scipy import signal as sig
import soundfile as sf
import torch, transformers
from transformers import EncodecModel

SEED, SR, H, T, MID = 20260621, 24000, 320, 90, 45
GAPS = (5,9)
DEV = 'cuda:0'
TAU, FLOOR = .25, 1e-4
FIXED = ['B','C','ZeroFill','LinearFade','Replay2Pre','Replay4Pre','Replay2Post','Replay4Post']
ALL = ['A','D'] + FIXED
CAPS = dict(zip(['S1','S2','S3','S4','S5','S6','DIAGNOSTIC_ONLY'],[90,90,120,150,210,180,30]))
summary = dict(experiment='R21-EXP-P1-PILOT',seed=SEED,stages={s:'NOT_RUN' for s in CAPS},
               verdict='NOT_RUN',tau_v=TAU,silence_rms=FLOOR,device=DEV,fp32=True,tf32=False)
charges = []
rows = {'synth':[], 'speech':[], 'controls':[]}
curves = []
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rms(x):
    return np.sqrt(np.mean(x*x))

def synthetic():
    rng = np.random.default_rng(SEED)
    data, shams, meta = [], [], []
    t = np.arange(T*H)/SR
    m = MID*H
    band = sig.butter(6,[2000,7000], btype='bandpass',fs=SR,output='sos')
    for i,d in enumerate(['LH']*24+['HL']*24+['VU']*8+['UV']*8):
        lo = rng.uniform(110,145)
        hi = rng.uniform(max(220,lo*2**.85),290)
        v = rng.uniform(120,240)
        a,b = dict(LH=(lo,hi),HL=(hi,lo),VU=(v,0.),UV=(0.,v))[d]
        form = rng.uniform([400,1100,2400],[850,2050,3400])
        phase, tilt, level = rng.uniform(0,2*np.pi),rng.uniform(1.02,1.35),rng.uniform(.045,.115)
        noise = sig.sosfilt(band,rng.normal(size=len(t)))
        def sound(f):
            if f == 0: return noise.copy()
            # Spectral envelope of a tilted, phase-coherent pulse train.
            n = np.arange(1, int(10000/f)+1)
            freq = n*f
            gain = np.ones_like(freq)
            for fc,bw,amp in zip(form,[100,150,210],[4.,3.,2.]):
                gain += amp/(1+((freq-fc)/bw)**2)
            coef = gain/n**tilt
            angle = 2*np.pi*f*(t-.6)+phase
            y = np.zeros_like(t)
            for h,c in zip(n,coef):
                y += c*np.cos(angle*h)
            return y
        pre,post = sound(a)[:m],sound(b)
        pre *= level/rms(pre)
        post *= level/rms(post[m:])
        data.append(np.r_[pre,post[m:]])
        shams.append(post)
        meta.append(dict(source=f'syn{i+1:02d}',direction=d,old_hz=a,new_hz=b,
                         f1=form[0],f2=form[1],f3=form[2],initial_phase_rad=phase,tilt=tilt,target_rms=level))
    return meta,np.asarray(data,np.float32),np.asarray(shams,np.float32)

def yin(w):
    """Overlap-normalized squared differences, then cumulative mean normalization."""
    shape = w.shape[:-1]
    x = w.reshape(-1,480).cpu().contiguous()
    rms0 = x.square().mean(1).sqrt()
    x = x-x.mean(1,keepdim=True)
    # FFT is zero padded to >= 480+320 for a linear correlation at every required lag.
    ac = torch.fft.irfft(torch.fft.rfft(x,n=1024).abs().square(),n=1024)[:,1:321]
    e = torch.nn.functional.pad(x.square().cumsum(1),(1,0))
    lag = torch.arange(1,321,device=x.device)
    diff = (e[:,480-lag]+e[:,480:481]-e[:,lag]-2*ac).clamp_min(0)/(480-lag)
    cm = diff*lag/diff.cumsum(1).clamp_min(1e-20)
    c = cm[:,62:]
    # First qualifying valley, including the endpoint if still falling.
    valley = (c<TAU) & (c<=cm[:,61:319]) & (c<=torch.nn.functional.pad(c[:,1:],(0,1),value=2))
    idx = torch.where(valley.any(1),valley.int().argmax(1),c.argmin(1))+63
    valid = (rms0>FLOOR) & (x.square().mean(1)>1e-12) & (c.amin(1)<TAU)
    return torch.where(valid,SR/idx,0.).view(shape),rms0.view(shape)

def encode(waves):
    x = torch.as_tensor(waves,device=DEV,dtype=torch.float32)[:,None]
    codes = model.encode(x,bandwidth=3.0,return_dict=True).audio_codes
    assert tuple(codes.shape)==(1,len(waves),4,T),codes.shape
    z = model.quantizer.decode(codes[0].transpose(0,1))
    assert z.shape==(len(waves),128,T) and z.dtype==torch.float32
    return z

def recurrent(x,state=None):
    q = x.permute(2,0,1).contiguous()
    out,hc = lstm(q,state)
    assert all(s.shape==(2,x.size(0),512) for s in hc)
    return (out+q).permute(1,2,0),hc

def tail(y):
    for layer in layers[2:]:
        y = layer(y)
    return y[:,0]

def split(x,r):
    pre,hc = recurrent(x[:,:,:r])
    post,_ = recurrent(x[:,:,r:],hc)
    return tail(torch.cat((pre,post),dim=2))

def bounds(g):
    l = MID-g//2
    return l,l+g

def arms(z,g,names,check=False):
    l,r = bounds(g)
    rep = z.clone()
    rep[:,:,l:r] = z[:,:,l-1:l]
    assert torch.equal(rep[:,:,r:],z[:,:,r:])
    x = layers[0](rep)
    pre,A = recurrent(x[:,:,:r])
    suffix = x[:,:,r:]
    if check: x_ref,pre_ref = x.clone(),pre.clone()
    zero = tuple(torch.zeros_like(v) for v in A)
    states = dict(A=A,C=zero)
    if 'B' in names: states['B'] = recurrent(x[:,:,:l])[1]
    if 'D' in names: states['D'] = recurrent(layers[0](z[:,:,:r]))[1]
    result = {}
    checks = {}
    for name in names:
        if name in ('ZeroFill','LinearFade'):
            alt = rep.clone()
            if name=='ZeroFill': alt[:,:,l:r]=0
            else: alt[:,:,l:r] *= torch.arange(g-1,-1,-1,device=DEV)/g
            result[name] = model.decoder(alt)[:,0]
            continue
        if name.startswith('Replay'):
            n = int(name[6])
            history = x[:,:,l-n:l] if name.endswith('Pre') else suffix[:,:,:n]
            states[name] = recurrent(history,zero)[1]
        post,_ = recurrent(suffix,states[name])
        y = torch.cat([pre,post],2)
        if check:
            checks[name] = dict(x_pre_equal=torch.equal(x[:,:,:r].view(torch.int32),x_ref[:,:,:r].view(torch.int32)),
                                x_post_equal=torch.equal(suffix.view(torch.int32),x_ref[:,:,r:].view(torch.int32)),
                                y_pre_equal=torch.equal(y[:,:,:r].view(torch.int32),pre_ref.view(torch.int32)))
        result[name] = tail(y)
        if name.endswith('Post'):
            # Buffer n valid frames, replay them from the warmed state, then
            # crossfade A into this replay waveform over n frames.
            fade = torch.linspace(0,1,n*H,device=DEV)
            seg = slice(r*H,(r+n)*H)
            result[name][:,seg] = torch.lerp(result['A'][:,seg],result[name][:,seg],fade)
    if check:
        for name,w in result.items():
            checks[name]['wave_prefix_max_abs'] = (w[:,:r*H]-result['A'][:,:r*H]).abs().max().item()
            checks[name]['wave_prefix_bit_equal'] = torch.equal(w[:,:r*H].view(torch.int32),result['A'][:,:r*H].view(torch.int32))
        return checks
    return result

def label(meta,f,level):
    # 1 old, 2 new, 0 invalid. Silence has no event label.
    old,new = [np.array([m[k] for m in meta])[:,None] for k in ('old_hz','new_hz')]
    def hit(ref):
        return np.where(ref==0,f==0,abs(f-ref)<=ref*.2)
    return np.where(level<=FLOOR,0,np.where(hit(old),1,np.where(hit(new),2,0)))

def evaluate(dataset,meta,g,clean,outputs,phase,emit_curve=True):
    r = bounds(g)[1]
    names = list(outputs)
    seg = slice(r*H,r*H+4800)
    waves = torch.stack([clean[:,seg]]+[outputs[n][:,seg] for n in names])
    f,level = yin(waves.unfold(-1,480,240))
    f,level = f.cpu().numpy(),level.cpu().numpy()
    lab = label(meta,f,level)
    assert lab.shape==(len(names)+1,len(meta),19)
    energy = waves[0].double().square().view(len(meta),15,H).sum(-1)
    err = (waves.double()-waves[0].double()).square().reshape(len(waves),len(meta),15,H).sum(-1)
    L = (err.sum(-1)/(energy.sum(-1)+1e-12)).cpu().numpy()
    frame = (err/(energy+1e-12)).cpu().numpy()
    contrib = (err/(energy.sum(-1,keepdim=True)+1e-12)).cpu().numpy()
    assert np.isfinite(L).all()
    old = (lab==1)
    ctr = (240+240*np.arange(19))//H
    for j,name in enumerate(names,1):
        for i,m in enumerate(meta):
            a = lab[j,i]
            uv = (f[j,i]==0)&(level[j,i]>FLOOR)
            invalid = a==0
            incorrect = invalid | (uv != (m['new_hz']==0))
            raw,base = int(old[j,i].sum())*10,int(old[0,i].sum())*10
            rows[dataset].append(dict(**m,phase=phase,gap=g,arm=name,raw_ms=raw,clean_ms=base,
                T_ms=raw-base,L=float(L[j,i]),correct=float((a==2).mean()),
                invalid=float(invalid.mean()),unvoiced=float(uv.mean()),invalid_or_uv=float((invalid|uv).mean()),
                invalid_or_wrong_voicing=float(incorrect.mean()),labels=''.join('XON'[v] for v in a),
                clean_labels=''.join('XON'[v] for v in lab[0,i]),recovery_frame=r))
        if emit_curve:
            for k in range(15):
                idx = ctr==k
                curves.append(dict(dataset=dataset,phase=phase,gap=g,arm=name,k=k,
                    start_ms=k*1000/75,end_ms=(k+1)*1000/75,L_k=float(frame[j,:,k].mean()),
                    L_contribution=float(contrib[j,:,k].mean()),windows_per_source=int(idx.sum()),
                    raw_ms=float(10*old[j][:,idx].sum(1).mean()),
                    T_ms=float(10*(old[j][:,idx].sum(1)-old[0][:,idx].sum(1)).mean()),
                    invalid=float((lab[j][:,idx]==0).mean()) if idx.any() else None))

def run_arms(dataset,meta,z,clean,names,phase):
    for g in GAPS:
        out = arms(z,g,names)
        evaluate(dataset,meta,g,clean,out,phase)

def vectors(dataset,arm,key='T_ms',direction=None):
    grouped = {}
    for row in rows[dataset]:
        if row['arm']==arm and (direction is None or row['direction'] in direction):
            grouped.setdefault(row['source'],{})[row['gap']] = row[key]
    assert all(set(v)==set(GAPS) for v in grouped.values())
    return np.asarray([np.mean(list(v.values())) for v in grouped.values()])

PITCH = ('LH','HL')
def med(x): return float(np.median(x))
def avg(x): return float(np.mean(x))
def stats(ds,names,d=None):
    results = {}
    for n in names:
        def vec(k): return vectors(ds,n,k,d)
        t = vec('T_ms')
        results[n] = dict(n=len(t),median_T_ms=med(t),mean_T_ms=avg(t),
            median_raw_ms=med(vec('raw_ms')),mean_L=avg(vec('L')),invalid=avg(vec('invalid')),
            uv=avg(vec('unvoiced')),invalid_or_uv=avg(vec('invalid_or_uv')),
            invalid_or_wrong_voicing=avg(vec('invalid_or_wrong_voicing')))
    return results

def s1():
    global model,layers,lstm,meta,waves,sham,z,clean
    assert torch.cuda.device_count()==1
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    model = EncodecModel.from_pretrained(str(MODEL),local_files_only=True,dtype=torch.float32).eval().requires_grad_(False).to(DEV)
    layers = model.decoder.layers
    lstm = layers[1].lstm
    assert len(layers)==16 and model.config.use_causal_conv and model.config.sampling_rate==SR
    assert lstm.num_layers==2 and lstm.hidden_size==512 and not lstm.batch_first
    assert all(p.dtype==torch.float32 for p in model.parameters())
    summary.update(gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,
        transformers_version=transformers.__version__,weights_sha256=sha(MODEL/'model.safetensors'),
        script_sha256=sha(Path(__file__)),config_sha256=sha(MODEL/'config.json'))
    meta,waves,sham = synthetic()
    z = encode(waves)
    clean = model.decoder(z)[:,0]
    assert clean.shape==(64,28800)
    tests = {}
    passed = True
    for g in GAPS:
        r = bounds(g)[1]
        pred = split(layers[0](z),r)
        e = ((pred-clean).norm(dim=1)/clean.norm(dim=1)).max().item()
        test = arms(z,g,list('ABCD'),check=True)
        tests[g] = dict(max_source_nrmse=e,prefix=test)
        passed &= e<=1e-4 and all(all(v if k!='wave_prefix_max_abs' else v==0 for k,v in t.items()) for t in test.values())
    return passed,dict(cadence_hz=SR/H,samples_per_frame=H,K=4,state_shape=[2,len(meta),512],checks=tests)

def s2():
    zz = encode(sham)
    ref = model.decoder(zz)[:,0]
    for g in GAPS:
        evaluate('synth',meta,g,clean,dict(Clean=clean),'S2')
        evaluate('controls',meta,g,ref,dict(Sham=arms(zz,g,['A'])['A']),'S2',False)
        # Uninterrupted stream, split at each paired recovery index.
        evaluate('controls',meta,g,clean,dict(ZeroGap=split(layers[0](z),bounds(g)[1])),'S2',False)
    rates = {d:avg(vectors('synth','Clean','correct',[d])) for d in ['LH','HL','VU','UV']}
    sh = {n:med(vectors('controls',n)) for n in ['Sham','ZeroGap']}
    return min(rates.values())>=.9 and max(sh.values())<=5,dict(clean_correct=rates,median_excess_ms=sh)

def pitch(n,key='T_ms'):
    x = vectors('synth',n,key,PITCH)
    assert len(x)==48
    return x

def s3():
    run_arms('synth',meta,z,clean,['A'],'S3')
    a = pitch('A')
    dirs = {d:med(vectors('synth','A','T_ms',[d])) for d in PITCH}
    n = int((a>=20).sum())
    return med(a)>=20 and n>=24 and min(dirs.values())>=10,dict(median_ms=med(a),n_ge20=n,by_direction=dirs)

def s4():
    run_arms('synth',meta,z,clean,['B','D'],'S4')
    a,b,d = map(pitch,'ABD')
    n = int((a>d).sum())
    ab = [int((a>b).sum()),int((b>a).sum())]
    gain = 1-avg(pitch('D','L'))/avg(pitch('A','L'))
    delta = med(a)-med(d)
    return (delta>=10 and n>=31 and gain>=.15 and med(abs(a-b))>=10 and max(ab)>=31),dict(
        A_minus_D_medians_ms=delta,median_paired_A_minus_D_ms=med(a-d),n_D_better=n,L_reduction=gain,
        median_abs_AB_ms=med(abs(a-b)),A_gt_B_and_B_gt_A=ab)

def s5():
    run_arms('synth',meta,z,clean,['A']+[n for n in FIXED if n!='B'],'S5')
    # A was needed as a waveform for crossfading only.
    for table in [rows['synth'],curves]:
        table[:] = [v for v in table if not (v['phase']=='S5' and v['arm']=='A')]
    data = stats('synth',ALL,PITCH)
    def eligible(n):
        return (data[n]['mean_L']<=1.05*data['A']['mean_L'] and
                data[n]['invalid_or_wrong_voicing']<=data['A']['invalid_or_wrong_voicing']+.02)
    ok = [n for n in FIXED if eligible(n)]
    if not ok: return False,dict(eligible=[],reason='no eligible fixed comparator')
    best = min(ok,key=lambda n:(data[n]['median_T_ms'],data[n]['mean_L']))
    gap = med(pitch('A'))-med(pitch('D'))
    retained = (med(pitch(best))-med(pitch('D')))/gap
    return med(pitch(best))>=10 and retained>=.25,dict(eligible=ok,best=best,retained=retained,stats=data)

def load_audio(u):
    raw = Path(u['abs_path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==u['file_sha256']
    x,rate = sf.read(io.BytesIO(raw),dtype='float32')
    assert x.ndim==1 and rate==16000
    return sig.resample_poly(x,3,2)

def candidates(x):
    # On the 75 Hz grid, use 20 ms windows centered on frame boundaries.
    w = torch.tensor(x,device=DEV)[H-240:].unfold(0,480,H)
    f,e = yin(w)
    f,e = f.cpu().numpy(),e.cpu().numpy()
    centers = np.arange(MID,len(x)//H-MID+1)
    left = centers[:,None]+np.arange(-8,-1)-1
    right = centers[:,None]+np.arange(2,9)-1
    def side(i):
        hz = np.median(f[i],axis=1)
        stable = (abs(f[i]-hz[:,None])<=.2*hz[:,None]) & (e[i]>FLOOR)
        return hz,np.median(e[i],axis=1),stable.sum(1)
    a,ea,na = side(left)
    b,eb,nb = side(right)
    pitch_jump = abs(np.log2(np.maximum(a,1)/np.maximum(b,1)))
    switch = (a==0)^(b==0)
    contrast = np.where(switch,1,pitch_jump) + .15*abs(np.log2((ea+FLOOR)/(eb+FLOOR)))
    valid = (switch|((a*b>0)&(pitch_jump>np.log2(1.5)))) & (na>=5)&(nb>=5)&(np.maximum(ea,eb)>.005)
    # Ordered fallbacks still require a majority on both sides.
    valid2 = (switch|((a*b>0)&(pitch_jump>np.log2(1.5)))) & (na>=4)&(nb>=4)&(np.maximum(ea,eb)>.005)
    result = []
    for idx in [valid,valid2&~valid]:
        for i in np.argsort(-contrast,kind='stable')[idx[np.argsort(-contrast,kind='stable')]]:
            d = 'UV' if not a[i] else 'VU' if not b[i] else 'LH' if a[i]<b[i] else 'HL'
            result.append(dict(direction=d,old_hz=float(a[i]),new_hz=float(b[i]),
                      center_frame=int(centers[i]),contrast=float(contrast[i]),stable_min=int(min(na[i],nb[i]))))
    return result

def speech_clean():
    manifest = json.loads(MAN.read_bytes())
    u = manifest['utterances']
    ids = set(str(v['speaker_id']) for v in u)
    assert len(ids)==len(u)==32 and ids.isdisjoint(map(str,manifest['locked_confirm_speakers_excluded']))
    assert all(v['utt_id'].split('-')[0]==str(v['speaker_id']) and
               Path(v['abs_path']).name==v['utt_id']+'.flac' and
               v['source_pool'] in ('r20_fit','r20_dev','train.100_unlocked') for v in u)
    summary.update(manifest_sha256=sha(MAN),unlocked_speakers=32,excluded_overlap=0)
    with ThreadPoolExecutor(8) as pool:
        audio = list(pool.map(load_audio,u))
    options = [candidates(x) for x in audio]
    selected = {}
    pending = list(range(32))
    rank = 0
    while pending:
        assert all(rank<len(options[i]) for i in pending),('No clean-validated boundary',pending)
        mm = [dict(source=str(u[i]['speaker_id']),utt=u[i]['utt_id'],rank=rank+1,**options[i][rank]) for i in pending]
        crop = np.stack([audio[i][(m['center_frame']-MID)*H:(m['center_frame']+MID)*H] for i,m in zip(pending,mm)])
        latent = encode(crop)
        ref = model.decoder(latent)[:,0]
        idx = torch.tensor([-8,-7,-6,-5,-4,3,4,5,6,7],device=DEV)
        f,e = yin(ref.unfold(-1,480,H)[:,MID+idx])
        lab = label(mm,f.cpu().numpy(),e.cpu().numpy())
        for j,i in enumerate(pending):
            if (lab[j,:5]==1).sum()>=3 and (lab[j,5:]==2).sum()>=3 and 2 in lab[j,5:7] and 2 in lab[j,7:9]:
                selected[i] = (mm[j],latent[j].clone(),ref[j].clone())
        pending = [i for i in pending if i not in selected]
        rank += 1
    mm,zs,refs = zip(*(selected[i] for i in range(32)))
    return mm,torch.stack(zs),torch.stack(refs)

def speech(phase):
    mm,zs,refs = speech_clean()
    for g in GAPS:
        evaluate('speech',mm,g,refs,{'Clean':refs},phase)
    run_arms('speech',mm,zs,refs,ALL,phase)
    summary['speech_directions'] = {d:sum(m['direction']==d for m in mm) for d in ['LH','HL','VU','UV']}

def s6():
    speech('S6')
    best = summary['stages']['S5']['best']
    def loss(n): return vectors('speech',n,'L')
    gain_a = 1-avg(loss('D'))/avg(loss('A'))
    gain_fix = 1-avg(loss('D'))/avg(loss(best))
    wins = int((loss('D')<loss(best)).sum())
    subset = ('LH','HL','VU')
    t = [vectors('speech',n,'T_ms',subset) for n in 'AD']
    change = avg(t[0]-t[1]) if len(t[0]) else None
    return (gain_a>=.15 and gain_fix>=.1 and wins>=22 and change is not None and change>0),dict(
        best=best,L_reduction_vs_A=gain_a,L_reduction_vs_fixed=gain_fix,wins=wins,
        old_voiced_n=len(t[0]),mean_old_voiced_A_minus_D_ms=change)

def diagnostic():
    # Retain original gate rows. Only compute missing arms, using A for crossfade.
    existing = {v['arm'] for v in rows['synth']}
    if not set(ALL)<=existing:
        for g in GAPS:
            out = arms(z,g,['A']+[n for n in ALL if n not in existing])
            evaluate('synth',meta,g,clean,{k:v for k,v in out.items() if k not in existing},'DIAGNOSTIC_ONLY')
    speech('DIAGNOSTIC_ONLY')
    return True,dict(scope='descriptive only, cannot reopen gates')

def describe():
    tables = {}
    for ds,d,name in [('synth',None,'all64'),('synth',PITCH,'pitch48'),('synth',('VU','UV'),'voicing16'),
                      ('speech',None,'speech32')]:
        names = [n for n in ALL+['Clean'] if any(r['arm']==n for r in rows[ds])]
        if not names: continue
        stat = stats(ds,names,d)
        entry = dict(arms=stat)
        if 'D' in stat:
            a,b = stat['A'],stat['D']
            entry.update(A_minus_D_mean_L=a['mean_L']-b['mean_L'],D_residual_mean_L=b['mean_L'],
                state_share=1-b['mean_L']/a['mean_L'],residual_share=b['mean_L']/a['mean_L'],
                A_minus_D_median_T_ms=a['median_T_ms']-b['median_T_ms'],D_residual_median_T_ms=b['median_T_ms'])
        tables[name] = entry
    return tables

def dump():
    summary['charge'] = charges
    for path,data in [('pilot_per_source_synth',rows['synth']),('pilot_per_speaker_speech',rows['speech']),
                      ('pilot_controls',rows['controls']),('decay_curve',curves)]:
        if data:
            with open(path+'.csv','w',newline='') as fp:
                w = csv.DictWriter(fp,fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    Path('pilot_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

class Limit(BaseException): pass
def timeout(*_): raise Limit('time limit')
def phase(name,func):
    start = time.perf_counter()
    cap = CAPS[name]-sum(c["wall_s"] for c in charges if c["phase"]==name)
    deadline = min(t_start+900,start+cap)
    result = 'ERROR'
    detail = {}
    print('Start',name,round(start-t_start,3),flush=True)
    signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-start-.25))
    try:
        if torch.cuda.is_initialized(): torch.cuda.reset_peak_memory_stats(0)
        ok,detail = func()
        torch.cuda.synchronize(0)
        result = 'PASS' if ok else 'FAIL'
        if name=='DIAGNOSTIC_ONLY': result='COMPLETED'
    except Limit:
        result='TIME_STOP'
    except Exception:
        detail=dict(error=traceback.format_exc())
        print(detail['error'],flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        end = time.perf_counter()
        if end>deadline: result='TIME_STOP'
        record = dict(phase=name,cap_s=cap,wall_s=end-start,cumulative_s=end-t_start,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(0),status=result)
        charges.append(record)
        with open('gpu_charge.jsonl','a') as fp: fp.write(json.dumps(record)+'\n')
        print(record,flush=True)
        summary['stages'][name] = dict(status=result,**detail)
    return result

@torch.inference_mode()
def main():
    global t_start
    signal.signal(signal.SIGALRM,timeout)
    if Path('gpu_charge.jsonl').exists():
        prior = json.loads(Path('attempt1_error.json').read_text())
        assert prior['verdict']=='ERROR' and 'multiple values' in prior['stages']['S2']['error']
        charges.extend(json.loads(line) for line in Path('gpu_charge.jsonl').read_text().splitlines())
        assert charges==prior['charge']
        summary['initial_instrumentation_error']='attempt1_error.json'
    else:
        with open('gpu_charge.jsonl','x'): pass
    t_start = time.perf_counter() - (charges[-1]["cumulative_s"] if charges else 0)
    watchdog = threading.Timer(899.9-(time.perf_counter()-t_start),os._exit,args=(124,))
    watchdog.daemon = True
    watchdog.start()
    for i,fn in enumerate([s1,s2,s3,s4,s5,s6],1):
        name = 'S'+str(i)
        status = phase(name,fn)
        if status!='PASS':
            summary.update(verdict='KILL_STOP' if status=='FAIL' else status,stop_stage=name)
            dump()
            if status=='FAIL' and 3<=i<=5 and time.perf_counter()-t_start<240:
                phase('DIAGNOSTIC_ONLY',diagnostic)
            break
    else:
        summary.update(verdict='PASS')
    summary['total_wall_to_last_phase_s']=charges[-1]['cumulative_s']
    summary['gpu_minutes']=charges[-1]['cumulative_s']/60
    dump()
    if summary['verdict'] in ('PASS','KILL_STOP'):
        key = 'DIAGNOSTIC_ONLY' if isinstance(summary['stages']['DIAGNOSTIC_ONLY'],dict) else 'observed'
        summary[key]=describe()
        dump()
    print(summary['verdict'],summary.get('stop_stage',''),flush=True)

if __name__=='__main__': main()
