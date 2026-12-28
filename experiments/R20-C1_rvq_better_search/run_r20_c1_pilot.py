"""R20-EXP-C1-PILOT. Offline, one visible CUDA device, no confirmation data."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback
from collections import Counter
from contextlib import contextmanager

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import transformers
from transformers import EncodecModel, WhisperForConditionalGeneration, WhisperProcessor

BASE = Path("$SEMCOM_DATA_ROOT")
CACHE = BASE / "code/.semcom_lead_cache"
PROJECT = BASE / "code/var-comm-semcom-lead-20261227"
MANIFEST = PROJECT / "rounds/R20/manifests/librispeech_r20_rvq_manifest.json"
ROOT = PROJECT / "experiments/R20-C1_rvq_better_search"
PYTHON = BASE / "var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
ENV = dict(PYTHONPATH=CACHE/"py_overlay_r19", TMPDIR=CACHE/"tmp", HF_HOME=CACHE/"hf",
           MPLCONFIGDIR=CACHE/"mpl", CUDA_VISIBLE_DEVICES="1", HF_HUB_OFFLINE="1",
           TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
           PYTHONDONTWRITEBYTECODE="1", CUDA_CACHE_DISABLE="1", OMP_NUM_THREADS="2",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8")
DEVICE = "cuda:0"
DEADLINES = dict(S1=120, S2=240, S3=320, S4=490, S5=610, S6=692)
ARMS = dict(G=(1,1,1,1), J=(16,16,16,1), P=(16,16,16,1),
            L=(1,1,46,1), E=(46,1,1,1))
summary = {"experiment":"R20-EXP-C1-PILOT", "verdict":"RUNNING", "attempt":2,
           "attempt1_charged_s":27.621,
           "gates":{k:{"status":"NOT_RUN","deadline_s":v} for k,v in DEADLINES.items()},
           "runtime":{"torch":torch.__version__, "transformers":transformers.__version__,
                      "precision":"FP64 Gram, direct validation and beam scoring. Native greedy, locked greedy prefix and codec FP32, TF32 disabled", "python":sys.executable}}
geometry = {}
rows, speakers, journal = [], [], []
signals, audio, codes, errors, index = {}, {}, {}, {}, {}
totals = Counter()
clock0 = None
stage = None
limit = None
phase_name = None


def manifest_entries():
    # Frozen byte offset of "fit_utterances". Read only these two terminal arrays.
    with MANIFEST.open("rb") as f:
        f.seek(1036)
        payload = f.read()
    assert payload.startswith(b'  "fit_utterances":')
    data = json.loads(b"{" + payload)
    assert list(data) == ["fit_utterances", "dev_utterances"]
    fit, dev = data.values()
    fs, ds = (Counter(x["speaker_id"] for x in group) for group in (fit, dev))
    assert len({x["utt_id"] for x in fit+dev}) == len(fit)+len(dev)
    for x in fit+dev:
        u = x["utt_id"]
        assert u.split("-")[0] == x["speaker_id"] and Path(u).name == u
        assert Path(x["abs_path"]) == CACHE/"datasets_r20/librispeech_dev_clean_r20"/(u+".flac")
    summary["split"] = dict(fit_speakers=len(fs), dev_speakers=len(ds), fit_utterances=len(fit),
                            dev_utterances=len(dev), fit_dev_overlap=len(fs.keys() & ds.keys()),
                            authorized_arrays_sha256=hashlib.sha256(payload).hexdigest())
    assert len(fs)==8 and len(ds)==16 and set(fs.values())=={8} and set(ds.values())=={6}
    assert fs.keys().isdisjoint(ds)
    return fit, dev


def read_audio(items):
    result = []
    for x in items:
        path = Path(x["abs_path"])
        assert not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest()==x["file_sha256"]
        wav, rate = sf.read(path, dtype="float32")
        assert rate == 16000 and wav.ndim==1
        result.append((wav, resample_poly(wav,3,2).astype(np.float32)))
    return result


def dump(name, obj):
    tmp = Path(name+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    tmp.replace(name)


def csv_dump(name, data):
    tmp = Path(name+".tmp")
    with tmp.open("w",newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for row in data for k in row)))
        w.writeheader()
        w.writerows(data)
    tmp.replace(name)


def elapsed():
    return time.perf_counter()-clock0


class Deadline(Exception):
    pass


def check():
    if elapsed() >= limit:
        raise Deadline


def register(name, n):
    totals[name] += n


def record(entry):
    journal.append(entry)
    with open("gpu_charge.jsonl","a") as f:
        f.write(json.dumps(entry)+"\n")
        f.flush()
    print(json.dumps(entry),flush=True)


@contextmanager
def phase(name):
    global phase_name
    check()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = totals.copy()
    t = time.perf_counter()
    phase_name = name
    try:
        yield
    finally:
        torch.cuda.synchronize()
        stop = time.perf_counter()
        counts = totals-before
        record(dict(stage=stage,phase=name,start_s=t-clock0,end_s=stop-clock0,wall_s=stop-t,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    candidate_evaluations=sum(counts.values()),by_search=dict(counts)))
        phase_name = None
    check()


def save():
    summary["total_candidate_evaluations"] = sum(totals.values())
    summary["candidate_counts"] = dict(totals)
    summary["peak_allocated_bytes"] = max((j["peak_allocated_bytes"] for j in journal),default=0)
    summary["gpu_phases"] = journal
    aggregate()
    csv_dump("pilot_per_utterance.csv",rows)
    csv_dump("pilot_per_speaker.csv",speakers)
    dump("geometry_diagnostics.json",geometry)
    dump("pilot_summary.json",summary)


def aggregate():
    speakers.clear()
    for sp in dict.fromkeys(r["speaker_id"] for r in rows):
        group = [r for r in rows if r["speaker_id"]==sp]
        n = sum(r.get("n_frames",0) for r in group)
        s = dict(speaker_id=sp,n_utterances=len(group),n_frames=n)
        for k in group[0]:
            if not all(k in r for r in group):
                continue
            vals = [r[k] for r in group]
            if k.startswith(("mse_","flip_")):
                s[k] = sum(v*r["n_frames"] for v,r in zip(vals,group))/n
            elif k.startswith("sisdr_"):
                s[k] = sum(vals)/len(vals)
            elif k.startswith(("edits_","bytes_","tokens_","mismatches_","losses_","packets_")) or k=="words":
                s[k] = sum(vals)
            elif k.startswith("max_abs_"):
                s[k] = max(vals)
        for k in list(s):
            if k.startswith("edits_"):
                s["wer_"+k[6:]] = 100*s[k]/s["words"]
        for a in ("J","J_safe","P","L","E"):
            for d,key,sign in [(1,"H1",1),(2,"H",1),(4,"F",-1)]:
                k = f"mse_{a}{d}"
                if k in s:
                    g = s[f"mse_G{d}"]
                    s[f"{key}_{a}_pct"] = sign*100*(s[k]-g)/g
        for d in (1,2,4):
            if f"sisdr_J{d}" in s:
                s[f"sisdr_J_minus_G{d}"] = s[f"sisdr_J{d}"]-s[f"sisdr_G{d}"]
        speakers.append(s)


def macro(k):
    return sum(s[k] for s in speakers)/len(speakers)


def headline():
    aggregate()
    return {k:macro(k) for k in speakers[0] if k.startswith(("F_","H_","H1_","mse_","sisdr_","wer_","flip_"))
            and all(k in s for s in speakers)}


def dist(r,c):
    # Same order of operations as HF EuclideanCodebook.quantize.
    return r.square().sum(-1,keepdim=True) - torch.matmul(2*r,c.T) + c.T.square().sum(0,keepdim=True)


def best_lex(scores, width):
    # Parents are in lexical order, children in codebook order. Integer priorities
    # break ties at the pruning cutoff without perturbing any float.
    if width==1:
        return scores.argmin(1,keepdim=True)
    cutoff = scores.topk(width,dim=1,largest=False,sorted=False).values.amax(1,keepdim=True)
    n = scores.shape[1]
    ids = torch.arange(n,device=scores.device,dtype=torch.int32)
    priority = torch.where(scores<cutoff,ids,torch.where(scores==cutoff,ids+n,ids+2*n))
    return priority.topk(width,dim=1,largest=False,sorted=False).indices.sort(1).values


def search(z, arm, label=None, width=None, return_pair=False):
    widths = ARMS[arm] if width is None else (width,width,width,1)
    outs, pairs = [], []
    # Preserve the native input shape and strides for singleton greedy paths.
    chunks = [z] if arm in ("G","L") and len(z)<=1024 else z.split(256 if max(widths)>16 else 512)
    for chunk in chunks:
        check()
        t = len(chunk)
        r = chunk[:,None,:]
        path = torch.empty(t,1,0,device=DEVICE,dtype=torch.long)
        row = torch.arange(t,device=DEVICE)[:,None]
        for j,w in enumerate(widths):
            # L must reproduce native G at both locked stages, including FP32 ties.
            native = arm=="G" or (arm=="L" and j<2)
            c = C[j] if native else C64[j]
            r = r.to(c.dtype)
            score = dist(r.reshape(-1,128),c).view(t,-1)
            register(label or arm,score.numel())
            if arm=="P" and j>=2:
                score = (score.view(t,-1,1024)*.5 + d2[:,:,None]*.5).view(t,-1)
            if return_pair and j==1:
                pair = score.argmin(1)
                pairs.append(torch.stack((path[row[:,0],pair//1024,0],pair%1024),1))
            pick = best_lex(score,w)
            parent, token = pick//1024, pick%1024
            path = torch.cat((path[row,parent],token[:,:,None]),2)
            if j<3:
                r = r[row,parent] - c[token]
            if arm=="P":
                if j==1:
                    d2 = score.gather(1,pick)
                if j==2:
                    d2 = d2.gather(1,parent)
        outs.append(path[:,0])
    return (torch.cat(outs),torch.cat(pairs)) if return_pair else torch.cat(outs)


def vectors(q):
    return [C[i][q[:,i]] for i in range(q.size(1))]


def mse(z,q):
    v = vectors(q)
    return torch.stack([(z-sum(v[:d])).square().mean(1) for d in (1,2,4)],1)


def exact(z,label,with_value=False):
    out,values = [],[]
    for x in z.double().split(32):
        check()
        a = dist(x,C64[0])
        b = C64[1].square().sum(1) - (2*x)@C64[1].T
        score = (a[:,:,None]+b[:,None,:]+2*gram).flatten(1)
        register(label,score.numel())
        ids = score.argmin(1)
        out.append(torch.stack([ids//1024,ids%1024],1))
        if with_value:
            values.append(score.gather(1,ids[:,None]).flatten())
    return (torch.cat(out),torch.cat(values)) if with_value else torch.cat(out)


def naive(z):
    answer = []
    for x in z.double():
        check()
        minima = torch.stack([((x-a)-C64[1]).square().sum(1).min(0).values for a in C64[0].unbind()])
        register("naive_pairs",1024**2)
        answer.append(minima.min())
    return torch.stack(answer)


def pair_score(z,q):
    return (z.double()-C64[0][q[:,0]]-C64[1][q[:,1]]).square().sum(1)


def decode(v,n):
    return codec.decoder(v.T[None])[0,0,:n]


def packet_bytes(n,d):
    full, rem = divmod(n,10)
    return full*(d*100//8)+(rem*d*10+7)//8


def evenly_spaced():
    chosen, verify = [], []
    for sp in dict.fromkeys(x["speaker_id"] for x in rows):
        ids = [i for i,r in enumerate(rows) if r["speaker_id"]==sp]
        # 6,5,5,6,5,5 frames. Deterministic midpoints of equal frame bins.
        for i,num in zip(ids,(6,5,5,6,5,5)):
            sl = index[i]
            points = [sl.start+(2*k+1)*(sl.stop-sl.start)//(2*num) for k in range(num)]
            chosen.extend(points)
            if num==6:
                verify.append(points[2])
    assert len(chosen)==512 and len(verify)==32
    geometry["subset_indices_global_zero_based"] = chosen
    geometry["validation_indices_global_zero_based"] = verify
    return torch.tensor(chosen,device=DEVICE),torch.tensor(verify,device=DEVICE)


def store_arm(a,q):
    codes[a] = q
    errors[a] = mse(Z,q)
    values = errors[a].cpu().numpy()
    diff = (q!=codes["G"]).cpu().numpy()
    for i,r in enumerate(rows):
        sl = index[i]
        for j,d in enumerate((1,2,4)):
            r[f"mse_{a}{d}"] = float(values[sl,j].mean(dtype=np.float64))
            r[f"flip_{a}{d}"] = float(diff[sl,:d].any(1).mean())


def s1():
    global C,C64,gram,Z,subset,zs
    with phase("EnCodec transfer and codebooks"):
        codec.to(DEVICE)
        assert not codec.config.normalize and codec.config.chunk_length_s is None
        C = [layer.codebook.embed for layer in codec.quantizer.layers[:4]]
        assert all(c.shape==(1024,128) and c.dtype==torch.float32 for c in C)
        C64 = [c.double() for c in C]
        gram = C64[0]@C64[1].T
    zs, native = [], []
    cursor = 0
    capture = []
    with phase("native bandwidths and encoder capture"):
        hook = codec.encoder.register_forward_hook(lambda module,args,z: capture.append(z))
        for i,(_,ref) in enumerate(dev_audio):
            check()
            wave = torch.from_numpy(ref).to(DEVICE)[None,None]
            signals[i] = wave[0,0]
            result = []
            for d in (2,4):
                out = codec.encode(wave,bandwidth=.75*d)
                assert out.audio_scales[0] is None and not out.last_frame_pad_length
                q = out.audio_codes[0,0].T
                assert q.shape==(math.ceil(len(ref)/320),d)
                register("HF"+str(d),q.numel()*1024)
                result.append(out)
            z = capture[-1][0].T
            capture.clear()
            n = len(z)
            zs.append(z)
            native.append(result)
            index[i] = slice(cursor,cursor+n)
            cursor += n
            r = rows[i]
            r.update(n_frames=n,n_samples24=len(ref),packets_total=(n+9)//10,
                     packets_partial=int(n%10>0),last_partial_frames=n%10,
                     bytes_k2=packet_bytes(n,2),bytes_K4=packet_bytes(n,4))
            r["mismatches_native_prefix"] = int((result[0].audio_codes!=result[1].audio_codes[:,:,:2]).sum())
        hook.remove()
        Z = torch.cat(zs)
    with phase("G"):
        g = torch.cat([search(z,"G") for z in zs])
    with phase("native comparisons and decoder validation"):
        store_arm("G",g)
        for i,pair in enumerate(native):
            check()
            r = rows[i]
            for d,out in zip((2,4),pair):
                q = out.audio_codes[0,0].T
                r[f"tokens_{d}"] = q.numel()
                r[f"mismatches_G{d}"] = int((q!=g[index[i],:d]).sum())
                n = len(signals[i])
                actual = codec.decode(out.audio_codes,out.audio_scales,
                                      last_frame_pad_length=out.last_frame_pad_length).audio_values[0,0,:n]
                own = decode(sum(vectors(q)),n)
                r[f"max_abs_{d}"] = float((own-actual).abs().max())
                signals["G"+str(d),i] = own
    with phase("Gram vs direct 32"):
        subset,valid = evenly_spaced()
        sample = Z[valid]
        opt,raw_min = exact(sample,"gram_validation",True)
        direct = naive(sample)
        dstar = pair_score(sample,opt)
        discrepancy = (direct-raw_min).abs()/direct.clamp_min(1e-30)
        rel = float(discrepancy.max())
        geometry["gram_validation"] = dict(raw_min=raw_min.tolist(),direct_min=direct.tolist(),
            recomputed_min=dstar.tolist(),relative_discrepancy=discrepancy.tolist(),
            recomputed_max_relative=float(((direct-dstar).abs()/direct.clamp_min(1e-30)).max()))
    stats = {k:sum(r[k] for r in rows) for k in rows[0] if k.startswith(
        ("n_frames","tokens_","mismatches_","packets_","bytes_","last_partial_frames"))}
    for d in (2,4):
        stats[f"max_abs_{d}"] = max(r[f"max_abs_{d}"] for r in rows)
        stats[f"agreement_{d}"] = 1-stats[f"mismatches_G{d}"]/stats[f"tokens_{d}"]
        stats[f"payload_bits_{d}"] = 10*d*cursor
        stats[f"partial_bytes_{d}"] = sum(packet_bytes(r["n_frames"]%10,d) for r in rows)
    stats.update(gram_max_relative_error=rel,native_prefix_agreement=1-stats["mismatches_native_prefix"]/stats["tokens_2"])
    summary["native"] = stats
    return dict(fit_dev_partition=True,locked_disjoint_verified=split_ok, greedy=stats["agreement_2"]==stats["agreement_4"]==1,
                decoder=max(stats["max_abs_2"],stats["max_abs_4"])<=1e-4,
                prefix=stats["native_prefix_agreement"]==1,
                payload=packet_bytes(10,2)==25 and packet_bytes(10,4)==50 and all(
                    r[f"bytes_{k}"]==(r["n_frames"]*d*10+7)//8 for r in rows for d,k in ((2,"k2"),(4,"K4"))),
                exact=rel<=1e-5)


def distribution(x):
    if x.numel()==0:
        return {"n":0,"mean":None}
    y = x.detach().cpu().numpy().astype(np.float64)
    return dict(n=len(y),mean=float(y.mean()),std=float(y.std()),min=float(y.min()),
                p05=float(np.quantile(y,.05)),median=float(np.median(y)),p95=float(np.quantile(y,.95)),
                max=float(y.max()))


def frequency(mask):
    return {"count":int(mask.sum()),"n":mask.numel(),
            "fraction":int(mask.sum())/mask.numel() if mask.numel() else None}


def diagnostics():
    g,j = codes["G"],codes["J"]
    f1 = g[:,0]!=j[:,0]
    f2 = (g[:,:2]!=j[:,:2]).any(1)
    delta4 = (errors["J"][:,2]-errors["G"][:,2])*128
    lose = delta4>0
    store_arm("J_safe",torch.where(lose[:,None],g,j))
    for i,r in enumerate(rows):
        r["losses_J4"] = int(lose[index[i]].sum())
    geometry.update(q1_flips=frequency(f1),pair_flips=frequency(f2),J_losses=frequency(lose),
                    zero_delta4_pair_flips=frequency(delta4[f2].abs()<1e-6),
                    zero_delta4_q1_flips=frequency(delta4[f1].abs()<1e-6),
                    zero_delta4_mse_q1_flips=frequency(delta4[f1].abs()<128e-6))
    groups = dict(all=torch.ones_like(f1),q1_flip=f1,pair_flip=f2,unchanged_prefix=~f2,
                  unchanged_all=(g==j).all(1),q2_only=f2 & ~f1)
    geometry["norms"] = {}
    for arm in ("G","J"):
        vec = vectors(codes[arm])
        nv = [v.norm(dim=1) for v in vec]
        measures = dict(zip(["c1","c2","c3","c4"],nv))
        measures["c2_over_c1"] = nv[1]/nv[0]
        measures["suffix_over_c1"] = sum(vec[1:]).norm(dim=1)/nv[0]
        geometry["norms"][arm] = {k:{name:distribution(v[mask]) for name,v in measures.items()}
                                  for k,mask in groups.items()}
    z = Z[f1]
    a = C[0][g[f1,0]]
    b = C[0][j[f1,0]]
    t = sum(vectors(j[f1])[1:])
    d1 = (z-a).square().sum(1)
    delta = (z-b).square().sum(1)-d1
    proj = 2*(t*(a-b)).sum(1)
    runner, runner_id = [], []
    for chunk,ids in zip(z.split(512),g[f1,0].split(512)):
        if not len(chunk):
            continue
        d = dist(chunk,C[0])
        register("boundary_rescore",d.numel())
        d.scatter_(1,ids[:,None],float("inf"))
        runner_id.append(d.argmin(1))
        runner.append(C[0][runner_id[-1]])
    second = torch.cat(runner) if runner else a
    gap = (z-second).square().sum(1)-d1
    geometry["boundary"] = dict(delta_ab=distribution(delta),margin_ab=distribution(delta/(2*(a-b).norm(dim=1))),
        projection=distribution(proj),crossing=frequency(proj>=delta),runner_up_gap=distribution(gap),
        runner_up_margin=distribution(gap/(2*(a-second).norm(dim=1))),
        J_selects_runner_up=frequency((second==b).all(1)),J_losses=frequency(lose[f1]))
    geometry["by_arm"] = {arm:{str(d):distribution(errors[arm][:,i]) for i,d in enumerate((1,2,4))}
                           for arm in ("G","J","J_safe")}


def curve():
    z = Z[subset]
    opt = exact(z,"gram_subset")
    star = pair_score(z,opt)/128
    out = dict(n=512,units="per-coordinate MSE",D2_star=distribution(star),arms={},widths={})
    for a in ("G","J","J_safe"):
        x = pair_score(z,codes[a][subset])/128
        out["arms"][a] = dict(D2=distribution(x),excess=distribution(x-star))
    for w in (4,16,64):
        q,pair = search(z,"J",f"width_{w}",w,True)
        m = mse(z,q)
        x = pair_score(z,pair)/128
        final = pair_score(z,q)/128
        out["widths"][w] = dict(best_D2=distribution(x),best_excess=distribution(x-star),
            exact_pair=frequency((pair==opt).all(1)),final_path_D2=distribution(final),
            final_excess=distribution(final-star),D4=distribution(m[:,2]))
    geometry["reference"] = out


def s2():
    with phase("J"):
        j = search(Z,"J")
    with phase("geometry and incumbent"):
        store_arm("J",j)
        diagnostics()
    with phase("exact and width curve"):
        curve()
    h = headline()
    h["both_positive"] = sum(s["F_J_pct"]>0 and s["H_J_pct"]>0 for s in speakers)
    h["pair_flip_fraction"] = geometry["pair_flips"]["fraction"]
    summary["S2_metrics"] = h
    return dict(full=h["F_J_pct"]>=2,prefix=h["H_J_pct"]>=2,both=h["both_positive"]>=12,
                flips=h["pair_flip_fraction"]>=.05)


def sisdr(x,y):
    x,y = x-x.mean(),y-y.mean()
    p = x*(x@y)/(x@x)
    return 10*torch.log10((p@p)/((y-p)@(y-p)))


def render(key,v,for_asr=True):
    for i,r in enumerate(rows):
        check()
        x = signals[i]
        y = signals.get((key,i))
        if y is None:
            y = decode(v[index[i]],len(x))
        assert x.shape==y.shape
        r["sisdr_"+key] = float(sisdr(x,y))
        if for_asr:
            audio[key,i] = resample_poly(y.cpu().numpy(),2,3).astype(np.float32)


def audible(for_asr):
    with phase("G J waveform SI-SDR"):
        for a in ("G","J"):
            v = vectors(codes[a])
            for d in (2,4,1):
                render(a+str(d),sum(v[:d]),for_asr and d!=1)
    h = headline()
    for d,direction in ((4,1),(2,-1),(1,-1)):
        k = f"sisdr_J_minus_G{d}"
        h[f"n_direction_{d}"] = sum(direction*s[k]>0 for s in speakers)
    return h


def s3():
    h = audible(True)
    summary["S3_metrics"] = h
    return dict(full=h["sisdr_J_minus_G4"]>=.2,full_speakers=h["n_direction_4"]>=12,
                prefix=-h["sisdr_J_minus_G2"]>=.3,prefix_speakers=h["n_direction_2"]>=12)


def edit_distance(a,b):
    prev = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur = [i]
        for j,y in enumerate(b,1):
            cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+int(x!=y)))
        prev = cur
    return prev[-1]


def transcribe(keys,language="en"):
    assert language=="en" and whisper.generation_config.is_multilingual is False
    normalize = processor.tokenizer.normalize
    jobs = [(key,i) for i in range(len(rows)) for key in keys]
    jobs.sort(key=lambda job:len(audio[job]))
    for off in range(0,len(jobs),32):
        check()
        batch = jobs[off:off+32]
        inputs = processor.feature_extractor([audio[j] for j in batch],sampling_rate=16000,
                      return_tensors="pt",return_attention_mask=True,device=DEVICE)
        # English is fixed in small.en. Passing a multilingual language token raises ValueError.
        out = whisper.generate(inputs.input_features.to(DEVICE),attention_mask=inputs.attention_mask.to(DEVICE),
            num_beams=5,do_sample=False,temperature=0.0,condition_on_prev_tokens=False,
            compression_ratio_threshold=None,logprob_threshold=None,no_speech_threshold=None,
            return_timestamps=False)
        hyps = processor.batch_decode(out.cpu(),skip_special_tokens=True)
        assert len(hyps)==len(batch)
        for (key,i),hyp in zip(batch,hyps):
            ref = normalize(dev[i]["transcript"]).split()
            assert ref
            rows[i]["words"] = len(ref)
            rows[i]["edits_"+key] = edit_distance(ref,normalize(hyp).split())


def s4():
    global processor,whisper
    with phase("Whisper load"):
        path = CACHE/"models/whisper-small.en"
        processor = WhisperProcessor.from_pretrained(path,local_files_only=True)
        whisper = WhisperForConditionalGeneration.from_pretrained(path,local_files_only=True).eval().float().to(DEVICE)
        for i,(wav,_) in enumerate(dev_audio):
            audio["clean",i] = wav
    with phase("Whisper clean G J"):
        transcribe(["clean","G4","J4","G2","J2"])
    h = headline()
    diff = [s["wer_J2"]-s["wer_G2"] for s in speakers]
    gap = h["wer_J2"]-h["wer_G2"]
    h.update(gap_pp=gap,relative_pct=100*gap/h["wer_G2"] if h["wer_G2"] else None,
             full_gap_pp=h["wer_J4"]-h["wer_G4"],worse=sum(d>0 for d in diff),
             min_loso_pp=(sum(diff)-max(diff))/15)
    summary["S4_metrics"] = h
    return dict(clean=h["wer_clean"]<=5,native=h["wer_G2"]<=20,
                prefix=gap>=2 and gap>=.15*h["wer_G2"],full=h["full_gap_pp"]<=.5,
                speakers=h["worse"]>=12,loso=h["min_loso_pp"]>=1)


def s5():
    with phase("FIT encode and ridge"):
        target = torch.cat([codec.encoder(torch.from_numpy(x).to(DEVICE)[None,None])[0].T
                            for _,x in read_audio(fit)])
        ymean = target.mean(0)
        for a in ("G","J"):
            q = search(target,a,"FIT_"+a)
            X = sum(vectors(q[:,:2]))
            mu = X.mean(0)
            X = X-mu
            cov = X.T@X
            lam = .001*cov.trace()/128
            summary["lambda_"+a] = float(lam)
            W = torch.linalg.solve(cov+lam*torch.eye(128,device=DEVICE),X.T@(target-ymean))
            pred = (sum(vectors(codes[a][:,:2]))-mu)@W+ymean
            for i,r in enumerate(rows):
                r["mse_adapt_"+a] = float((pred[index[i]]-Z[index[i]]).square().mean())
            render("adapt_"+a,pred)
    with phase("Whisper adapted"):
        transcribe(["adapt_G","adapt_J"])
    h = headline()
    gap = h["wer_adapt_J"]-h["wer_adapt_G"]
    h.update(adapt_gap_pp=gap,retained=gap/summary["S4_metrics"]["gap_pp"],
             worse=sum(s["wer_adapt_J"]>s["wer_adapt_G"] for s in speakers),
             adapted_mse_gap_pct=100*(h["mse_adapt_J"]/h["mse_adapt_G"]-1))
    summary["S5_metrics"] = h
    return dict(gap=gap>=1,retained=h["retained"]>=.5,speakers=h["worse"]>=11,
                native=h["wer_adapt_G"]-h["wer_G2"]<=.5,mse=h["adapted_mse_gap_pct"]>=1)


def extra_arms(arms=("P","L","E"),resume=False):
    for a in arms:
        label = "L_native" if a=="L" and resume else a
        with phase(label):
            # Preserve G's per-utterance FP32 matmul layout for L's locked prefix.
            q = torch.cat([search(z,"L",label) for z in zs]) if a=="L" else search(Z,a)
        with phase(a+" latent metrics"):
            if a=="L":
                assert torch.equal(q[:,:2],codes["G"][:,:2])
            store_arm(a,q)


def s6():
    extra_arms()
    keys = []
    with phase("full and prefix controls"):
        for a in ("P","L","E"):
            v = vectors(codes[a])
            for d in (2,4):
                key = a+str(d)
                render(key,sum(v[:d]))
                keys.append(key)
    seeds = (200501,200502)
    processes = ("iid","markov")
    with phase("paired packet assembly"):
        for process in processes:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                keep = []
                name = f"_{process}_{seed}"
                for r in rows:
                    lost = []
                    for u in rng.random(r["packets_total"]):
                        p = .5 if not lost or process=="iid" else (.8 if lost[-1] else .2)
                        lost.append(u<p)
                    r["packets_lost"+name] = sum(lost)
                    r["mask"+name] = "".join("1" if b else "0" for b in lost)
                    keep.extend(np.repeat(np.logical_not(lost),10)[:r["n_frames"]])
                mask = torch.tensor(keep,device=DEVICE)[:,None]
                for a in ARMS:
                    v = vectors(codes[a])
                    render(a+name,sum(v[:2])+mask*sum(v[2:]))
                    keys.append(a+name)
    with phase("Whisper packet and controls"):
        transcribe(keys)
    h = headline()
    for p in processes:
        for a in ARMS:
            for metric in ("wer_","sisdr_"):
                k = f"{metric}{a}_{p}"
                h[k] = sum(h[f"{k}_{s}"] for s in seeds)/2
        h["penalty_"+p] = h["wer_J_"+p]-h["wer_G_"+p]
        h["recovery_pp_"+p] = h["wer_J_"+p]-h["wer_P_"+p]
    def matches(a):
        return (totals[a]<=totals["P"] and h[f"sisdr_{a}4"]>=h["sisdr_P4"]-.05 and
                all(h[f"wer_{a}_{p}"]<=h[f"wer_P_{p}"]+.25 for p in processes))
    summary["S6_metrics"] = h
    return dict(penalty=all(h["penalty_"+p]>=.75 for p in processes),
        recovery=all(h["recovery_pp_"+p]>=.5*h["penalty_"+p] for p in processes),
        full=h["sisdr_P4"]-h["sisdr_G4"]>=.5*h["sisdr_J_minus_G4"],
        prefix=abs(h["wer_P2"]-h["wer_G2"])<=.5,
        competition=not any(matches(a) for a in ("L","E")),
        compute=all(totals[a]==len(Z)*1024*(1+sum(ARMS[a][:-1])) and
                    any(j["phase"]==a for j in journal) for a in ARMS))


def interrupt(signum,frame):
    raise Deadline


def hard_stop():
    # Last-resort process cutoff in case a CUDA call hangs beyond the soft alarm.
    os.write(2,b"GPU watchdog terminated the process. See last persisted phase.\n")
    os._exit(124)


def set_alarm(end,margin=0.5):
    global limit
    limit = end
    signal.setitimer(signal.ITIMER_REAL,max(.001,end-elapsed()-margin))


def diagnostic_addendum(failed):
    global stage
    stage = "DIAGNOSTIC_ONLY"
    start = elapsed()
    end = min(start+45,300 if failed=="S2" else DEADLINES["S6"])
    entry = summary[stage] = dict(start_s=start,deadline_s=end,trigger=failed,status="RUNNING")
    set_alarm(end)
    try:
        if failed=="S2":
            entry["audible"] = audible(False)
        else:
            entry["audible"] = summary["S3_metrics"]
        extra_arms()
        entry["metrics"] = headline()
        entry["status"] = "COMPLETE"
    except Deadline:
        entry["status"] = "TIME_LIMIT"
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        torch.cuda.synchronize()
        entry["end_s"] = elapsed()
        entry["wall_s"] = entry["end_s"]-start


@torch.inference_mode()
def run():
    global clock0,stage
    signal.signal(signal.SIGALRM,interrupt)
    clock0 = time.perf_counter()
    watchdog = threading.Timer(DEADLINES["S6"]-.1,hard_stop)
    watchdog.daemon = True
    watchdog.start()
    try:
        for stage,fn in zip(DEADLINES,(s1,s2,s3,s4,s5,s6)):
            gate = summary["gates"][stage]
            start = elapsed()
            gate.update(status="RUNNING",start_s=start)
            before = totals.copy()
            set_alarm(DEADLINES[stage],margin=1 if stage=="S6" else 0)
            try:
                if stage=="S1":
                    assert torch.cuda.device_count()==1
                    torch.cuda.set_device(0)
                    summary["runtime"]["device"] = torch.cuda.get_device_name(0)
                    assert "A800" in summary["runtime"]["device"]
                    torch.cuda.synchronize()
                    init = elapsed()
                    record(dict(stage=stage,phase="CUDA initialization",start_s=0,end_s=init,
                                wall_s=init,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                candidate_evaluations=0,by_search={}))
                checks = fn()
                gate["checks"] = checks
                torch.cuda.synchronize()
                check()
                gate["status"] = "PASS" if all(checks.values()) else "KILL_STOP"
            except Deadline:
                torch.cuda.synchronize()
                gate["status"] = "BUDGET_STOP"
            finally:
                signal.setitimer(signal.ITIMER_REAL,0)
                finish = elapsed()
                gate.update(end_s=finish,wall_s=finish-start,candidate_evaluations=sum((totals-before).values()),
                            peak_allocated_bytes=max((p["peak_allocated_bytes"] for p in journal
                                                     if p["stage"]==stage),default=0))
            print(stage,gate,flush=True)
            if gate["status"]!="PASS":
                summary.update(verdict=gate["status"],stopped_at=stage)
                save()
                if gate["status"]=="KILL_STOP" and stage in ("S2","S3") and elapsed()<250:
                    diagnostic_addendum(stage)
                break
            save()
        else:
            summary["verdict"] = "DEV_SURVIVOR_ONLY"
    except Exception:
        summary["exception"] = traceback.format_exc()
        if summary["verdict"]=="RUNNING":
            summary.update(verdict="ERROR",stopped_at=stage)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        torch.cuda.synchronize()
        summary["elapsed_s"] = elapsed()
        summary["combined_charged_s"] = summary["attempt1_charged_s"]+summary["elapsed_s"]
        watchdog.cancel()
        save()
        report()


def report_s1():
    """Summarize the completed S1 measurements without any new model calls."""
    native = summary["native"]
    validation = geometry["gram_validation"]
    indices = geometry["validation_indices_global_zero_based"]
    by_index = {}
    offset = 0
    for r in rows:
        n = int(r["n_frames"])
        for i,j in enumerate(indices):
            if offset<=j<offset+n:
                by_index[i] = dict(utt_id=r["utt_id"],speaker_id=r["speaker_id"],
                                   frame=j-offset,global_frame=j)
                r.update(validation_frame=j-offset,gram_min=validation["raw_min"][i],
                         direct_min=validation["direct_min"][i],
                         recomputed_min=validation["recomputed_min"][i],
                         relative_discrepancy=validation["relative_discrepancy"][i])
        offset += n
    for s in speakers:
        values = [float(r["relative_discrepancy"]) for r in rows
                  if r["speaker_id"]==s["speaker_id"] and r.get("relative_discrepancy","")!=""]
        s.update(validation_n=len(values),validation_exceedances=sum(v>1e-5 for v in values),
                 max_relative_discrepancy=max(values))
    rel = validation["relative_discrepancy"]
    failed = sorted((i for i,v in enumerate(rel) if v>1e-5),key=rel.__getitem__,reverse=True)
    validation["cases"] = [by_index[i] for i in range(len(indices))]
    geometry["S2_status"] = summary["gates"]["S2"]["status"]
    if "S2_metrics" in summary:
        geometry["S2_metrics"] = summary["S2_metrics"]
    geometry["sampling"] = ("Within each speaker in manifest order, take 6,5,5,6,5,5 bin midpoints "
                            "with floor rounding. S1 uses midpoint index 2 of the two six-bin utterances. "
                            "The 512 indices are a sampling plan only when S2 is NOT_RUN.")
    summary["S1_validation"] = dict(n=len(indices),tolerance=1e-5,exceedances=len(failed),
        speakers_with_exceedance=sum(int(s["validation_exceedances"]>0) for s in speakers),
        max_relative_discrepancy=max(rel),recomputed_max_relative=validation["recomputed_max_relative"],
        worst_case=by_index[rel.index(max(rel))],criterion="maximum relative discrepancy of raw FP64 Gram minima vs direct minima")
    summary["S1_greedy_macro_mse"] = {str(d):sum(float(s[f"mse_G{d}"]) for s in speakers)/len(speakers)
                                      for d in (1,2,4)}
    csv_dump("pilot_per_utterance.csv",rows)
    csv_dump("pilot_per_speaker.csv",speakers)
    dump("geometry_diagnostics.json",geometry)
    dump("pilot_summary.json",summary)


def geometry_report(lines):
    h = summary["S2_metrics"]
    b = geometry["boundary"]
    def freq(x):
        return f"{x['count']:,}/{x['n']:,} ({100*x['fraction']:.4f}%)" if x['n'] else "0/0"
    lines.extend(["","## S2 · DEV latent distortion","",
        "Positive F means less full-depth error than G. Positive H or H1 means more prefix error. "
        "MSE pools frames within speaker. Relative changes are averaged across 16 speakers.","",
        "|Check|Observed|Required|","|---|---:|---:|",
        f"|F at K = 4|{h['F_J_pct']:+.5f}%|≥ 2%|",
        f"|H at k = 2|{h['H_J_pct']:+.5f}%|≥ 2%|",
        f"|Both positive|{h['both_positive']}/16|≥ 12/16|",
        f"|Changed pair|{freq(geometry['pair_flips'])}|≥ 5%|",
        f"|H1 at k = 1|{h['H1_J_pct']:+.5f}%|Diagnostic only|","",
        f"{sum(s['H_J_pct']>=2 for s in speakers)}/16 speakers reached a 2% two-stage MSE increase. "
        "The gate applies to mean H across speakers. The larger k = 1 effect cannot satisfy it.","",
        "### Speakers with the smallest two-stage H","",
        "|Speaker|Frames|F (%)|H (%)|H1 (%)|Changed pair (%)|","|---|---:|---:|---:|---:|---:|"])
    for s in sorted(speakers,key=lambda s:s["H_J_pct"])[:4]:
        lines.append(f"|{s['speaker_id']}|{s['n_frames']}|{s['F_J_pct']:+.4f}|{s['H_J_pct']:+.4f}|"
                     f"{s['H1_J_pct']:+.4f}|{100*s['flip_J2']:.3f}|")
    lines.extend(["","### Frame-weighted selected-codeword norms","",
        "Ratios are means of framewise ratios. The suffix is the vector sum of codewords 2 through 4. "
        "Groups compare J against G.","",
        "|Arm|Group|Frames|c1|c2|c3|c4|c2 / c1|Suffix / c1|","|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for a,groups in geometry["norms"].items():
        for k,v in groups.items():
            means = "|".join(f"{m['mean']:.5f}" if m['n'] else "—" for m in v.values())
            lines.append(f"|{a}|{k}|{v['c1']['n']:,}|{means}|")
    lines.extend(["","### Active Voronoi boundaries","",
        f"First-codeword flips occurred on {freq(geometry['q1_flips'])} frames. Among those flips, "
        f"J picked the runner-up on {freq(b['J_selects_runner_up'])}. Here a is the greedy first vector, "
        "b is J’s first vector and t is J’s suffix. The gap is the increase in squared distance from a to b. "
        "The margin divides the gap by twice the distance between the two codewords.","",
        "|Quantity on first-codeword flips|Mean|Median|95th percentile|","|---|---:|---:|---:|"])
    for k,label in (("runner_up_gap","Nearest to second-nearest gap"),("runner_up_margin","Runner-up margin"),
                    ("delta_ab","Selected gap δ"),("margin_ab","Selected margin"),("projection","2tᵀ(a−b)")):
        vals = "|".join(f"{b[k][v]:.6g}" if b[k]["n"] else "—" for v in ("mean","median","p95"))
        lines.append(f"|{label}|{vals}|")
    lines.extend(["",f"The projection reached or exceeded δ on {freq(b['crossing'])} flips. "
        f"J lost to G at depth four on {freq(geometry['J_losses'])} frames overall and {freq(b['J_losses'])} "
        "first-codeword flips. J_safe substitutes G on precisely those losing frames. "
        f"Absolute change in summed squared error below 1e-6 occurred on {freq(geometry['zero_delta4_q1_flips'])} "
        f"first-codeword flips and {freq(geometry['zero_delta4_pair_flips'])} pair flips.","",
        "### Exhaustive two-stage reference",""])
    ref = geometry["reference"]
    lines.extend([f"Across 512 fixed frames (32 per speaker, 6/5/5/6/5/5 per utterance), "
        f"mean optimal D₂* was {ref['D2_star']['mean']:.9f} per coordinate. "
        "Best pair refers to the stage-two minimum before suffix search. Final pair follows the depth-four winner.","",
        "|Search|Best D₂|Best excess|Exact pair hits|Final D₂|Final excess|D₄|",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for a,v in ref["arms"].items():
        lines.append(f"|{a}|—|—|—|{v['D2']['mean']:.9f}|{v['excess']['mean']:.9f}|—|")
    for w,v in ref["widths"].items():
        lines.append(f"|B = {w}|{v['best_D2']['mean']:.9f}|{v['best_excess']['mean']:.9f}|"
                     f"{v['exact_pair']['count']}/512|{v['final_path_D2']['mean']:.9f}|"
                     f"{v['final_excess']['mean']:.9f}|{v['D4']['mean']:.9f}|")


def report():
    if "gram_validation" in geometry and "native" in summary:
        report_s1()
    lines = ["# R20-EXP-C1-PILOT · Attempt 2","",
             f"**{summary['verdict']} at {summary.get('stopped_at','S6')}** on LibriSpeech dev-clean with frozen EnCodec 24 kHz.",
             "", "## Gate log","","|Gate|Outcome|Cumulative s|Deadline s|Candidates|Failed checks|",
             "|---|---|---:|---:|---:|---|"]
    for name,gate in summary["gates"].items():
        fails = ", ".join(k for k,v in gate.get("checks",{}).items() if not v)
        end = f"{gate['end_s']:.4f}" if "end_s" in gate else "—"
        lines.append(f"|{name}|{gate['status']}|{end}|{gate['deadline_s']}|{gate.get('candidate_evaluations','—')}|{fails}|")
    lines.extend(["","## S1 · Implementation checks","",
        "FIT (8 speakers, 64 utterances), DEV (16 speakers, 96 utterances) and locked (16 speakers) "
        "had zero pairwise speaker overlap. Only the locked ID list was checked. No locked audio or transcripts were opened.",""])
    if "native" in summary:
        n = summary["native"]
        lines.extend([f"All {n['n_frames']:,} DEV frames used native FP32 with TF32 disabled for greedy search and decoding. "
            f"Native prefix agreement was {100*n['native_prefix_agreement']:.6f}%. "
            f"There were {n['packets_total']-n['packets_partial']:,} complete ten-frame packets and "
            f"{n['packets_partial']} final partial packets ({n['last_partial_frames']} frames). Byte totals include final padding.","",
            "|Depth|Greedy matched / total|Max waveform error|Full packet B|Partial B|Total B|",
            "|---|---:|---:|---:|---:|---:|"])
        for d,k in ((2,"k2"),(4,"K4")):
            nt = n[f"tokens_{d}"]
            lines.append(f"|{d}|{nt-n[f'mismatches_G{d}']:,} / {nt:,}|{n[f'max_abs_{d}']:.8g}|"
                         f"{packet_bytes(10,d)}|{n[f'partial_bytes_{d}']:,}|{n['bytes_'+k]:,}|")
        v = summary["S1_validation"]
        lines.extend(["",f"FP64 Gram and direct search each evaluated all 1,048,576 pairs on 32 fixed frames. "
            f"Maximum relative discrepancy was {v['max_relative_discrepancy']:.7g} "
            f"({v['exceedances']} above 1e-5). Direct FP64 residual verification of the selected pairs gave "
            f"{v['recomputed_max_relative']:.7g}. Beam scores used FP64, with L’s greedy prefix kept native.",""])
    if "S2_metrics" in summary:
        geometry_report(lines)
    diag = summary.get("DIAGNOSTIC_ONLY")
    if diag:
        lines.extend(["","## DIAGNOSTIC_ONLY","",f"{diag['status']} in {diag['wall_s']:.4f} s of 45 s after "
            f"{diag['trigger']}. The verdict is unchanged. No diagnostic results count as later gate passes.",""])
        if "recovery" in diag:
            lines.extend(["The first batched L calculation changed the greedy prefix on one of 37,688 frames. "
                "The assertion rejected that calculation. Its charge remains under L. The continuation restored "
                "the DEV latents and checked all per-utterance greedy MSEs against the saved results. "
                "L_native used G’s native per-utterance FP32 layout, then FP64 suffix scoring. "
                "All prefix tokens matched G. Only this verified L is included in the comparison. "
                "The GPU timer sums both allocations including reinitialization. No gates were repeated.",""])
    if "S2_metrics" in summary:
        h = headline()
        lines.extend(["","### Speaker-macro latent comparison","",
            "|Arm|MSE₁|MSE₂|MSE₄|H1 (%)|H (%)|F (%)|","|---|---:|---:|---:|---:|---:|---:|"])
        for a in ("G","J","J_safe","P","L","E"):
            if f"mse_{a}4" in h:
                vals = [h[f"mse_{a}{d}"] for d in (1,2,4)]+[h.get(f"{k}_{a}_pct",0) for k in ("H1","H","F")]
                lines.append("|"+a+"|"+"|".join(f"{x:.7f}" for x in vals)+"|")
        if "sisdr_J_minus_G1" in h:
            lines.extend(["","### SI-SDR at 24 kHz","",
                "Whole utterances were cropped to the reference length without alignment. Each speaker contributes "
                "the mean over six utterances. Positive J − G indicates better reconstruction by J.","",
                "|Depth|G (dB)|J (dB)|J − G (dB)|J better|G better|","|---|---:|---:|---:|---:|---:|"])
            for d in (4,2,1):
                k = f"sisdr_J_minus_G{d}"
                lines.append(f"|{d}|{h[f'sisdr_G{d}']:.5f}|{h[f'sisdr_J{d}']:.5f}|{h[k]:+.5f}|"
                             f"{sum(s[k]>0 for s in speakers)}/16|{sum(s[k]<0 for s in speakers)}/16|")
            if diag and diag["trigger"]=="S2" and h["H_J_pct"]>0 and h["sisdr_J_minus_G2"]>0:
                lines.extend(["","At k = 2, J increased mean latent MSE yet improved mean waveform SI-SDR. "
                              "The latent penalty did not predict a lower mean SI-SDR at the primary prefix."])
    if summary["gates"]["S4"]["status"]=="NOT_RUN":
        lines.extend(["","Whisper WER, receiver adaptation and packet erasures were not evaluated. "
                      "The DEV results do not establish an intelligibility effect."])
    for k in ("S4_metrics","S5_metrics","S6_metrics"):
        if k in summary:
            lines.extend(["","## "+k,"","```json",json.dumps(summary[k],indent=2),"```"])
    lines.extend(["","## GPU accounting","",
        f"{summary['runtime'].get('device','CUDA')}. Attempt 2 used {summary['elapsed_s']:.4f} s of 692 s. "
        f"Including 27.621 s from Attempt 1, the combined charge was {summary['combined_charged_s']:.4f} s "
        f"({summary['combined_charged_s']/60:.4f} GPU-min of 12). "
        f"Peak allocation was {summary['peak_allocated_bytes']/2**20:.2f} MiB. "
        f"Total candidate evaluations were {summary['total_candidate_evaluations']:,}, including validation and diagnostics.","",
        "|Stage|Phase|Wall s|Peak MiB|Candidates|","|---|---|---:|---:|---:|"])
    for j in journal:
        lines.append(f"|{j['stage']}|{j['phase']}|{j['wall_s']:.4f}|{j['peak_allocated_bytes']/2**20:.2f}|{j['candidate_evaluations']:,}|")
    lines.extend(["","## Reproduction","","The recorded invocation requires an unused charge log.",
                  "","```bash","cd "+str(ROOT)])
    lines.extend("export "+k+"="+str(v) for k,v in ENV.items())
    lines.extend([str(PYTHON)+" run_r20_c1_pilot.py","```",""])
    if diag and "recovery" in diag:
        lines.extend(["The following one-time continuation used the interrupted diagnostic state. "
                      "A fresh run already uses the native layout and needs no continuation.","",
                      "```bash",str(PYTHON)+" run_r20_c1_pilot.py --finish-diagnostic","```",""])
    Path("PILOT_REPORT.md").write_text("\n".join(lines))


@torch.inference_mode()
def finish_diagnostic():
    """Resume only the interrupted L/E addendum, charging both CUDA sessions."""
    global clock0,stage,C,C64,Z,zs
    saved = json.loads(Path("pilot_summary.json").read_text())
    stage = "DIAGNOSTIC_ONLY"
    entry = saved[stage]
    assert saved["verdict"]=="KILL_STOP" and saved["stopped_at"]==entry["trigger"]=="S2"
    assert entry["status"]=="RUNNING" and "recovery" not in entry and "audible" in entry
    assert 'assert torch.equal(q[:,:2],codes["G"][:,:2])' in saved["exception"]
    assert summary["split"]==saved["split"] and saved["runtime"]["python"]==sys.executable
    journal.extend(json.loads(s) for s in Path("gpu_charge.jsonl").read_text().splitlines())
    assert journal==saved["gpu_phases"] and journal[-1]["phase"]=="L latent metrics"
    assert entry["deadline_s"]<=entry["start_s"]+45 and entry["deadline_s"]<300
    previous = saved["elapsed_s"]
    remaining = entry["deadline_s"]-previous
    assert 10<remaining<45
    totals.update(saved["candidate_counts"])
    geometry.update(json.loads(Path("geometry_diagnostics.json").read_text()))
    with open("pilot_per_utterance.csv") as f:
        data = list(csv.DictReader(f))
    assert [r["utt_id"] for r in data]==[r["utt_id"] for r in rows]
    rejected = {}
    for r,old in zip(rows,data):
        n = int(old["n_frames"])
        if float(old["flip_L2"]):
            rejected[r["utt_id"]] = round(n*float(old["flip_L2"]))
        for k,v in old.items():
            if k in r or not v or k.startswith(("mse_L","flip_L")):
                continue
            r[k] = json.loads(v)
    assert sum(rejected.values())==1
    entry["recovery"] = dict(first_allocation_s=previous,rejected_L_pair_flips=rejected,
                             initial_exception=saved.pop("exception"))
    summary.update(saved)
    signal.signal(signal.SIGALRM,interrupt)
    clock0 = time.perf_counter()-previous
    watchdog = threading.Timer(remaining-.1,hard_stop)
    watchdog.daemon = True
    watchdog.start()
    set_alarm(entry["deadline_s"],margin=1)
    try:
        assert torch.cuda.device_count()==1
        torch.cuda.set_device(0)
        assert torch.cuda.get_device_name(0)==summary["runtime"]["device"]
        torch.cuda.synchronize()
        t = elapsed()
        record(dict(stage=stage,phase="CUDA reinitialization",start_s=previous,end_s=t,
                    wall_s=t-previous,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    candidate_evaluations=0,by_search={}))
        with phase("restore DEV latents and native G"):
            codec.to(DEVICE)
            C = [layer.codebook.embed for layer in codec.quantizer.layers[:4]]
            C64 = [c.double() for c in C]
            zs,greedy = [],[]
            hook = codec.encoder.register_forward_hook(lambda module,args,z: zs.append(z[0].T))
            pos = 0
            for i,(_,ref) in enumerate(dev_audio):
                check()
                out = codec.encode(torch.from_numpy(ref).to(DEVICE)[None,None],bandwidth=3.0)
                q = out.audio_codes[0,0].T
                register("restore_HF4",q.numel()*1024)
                assert len(q)==rows[i]["n_frames"]
                greedy.append(q)
                index[i] = slice(pos,pos+len(q))
                pos += len(q)
            hook.remove()
            Z = torch.cat(zs)
            codes["G"] = torch.cat(greedy)
            values = mse(Z,codes["G"]).cpu().numpy()
            for i,r in enumerate(rows):
                for j,d in enumerate((1,2,4)):
                    assert float(values[index[i],j].mean(dtype=np.float64))==r[f"mse_G{d}"]
            entry["recovery"]["exact_greedy_mse_checks"] = len(rows)*3
        extra_arms(("L","E"),resume=True)
        entry["recovery"]["verified_L_prefix_tokens"] = 2*len(Z)
        entry["metrics"] = headline()
        entry["status"] = "COMPLETE"
    except Deadline:
        entry["status"] = "TIME_LIMIT"
    except Exception:
        entry.update(status="ERROR",exception=traceback.format_exc())
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        torch.cuda.synchronize()
        end = elapsed()
        watchdog.cancel()
        entry.update(end_s=end,wall_s=end-entry["start_s"])
        entry["recovery"]["second_allocation_s"] = end-previous
        summary.update(elapsed_s=end,combined_charged_s=end+summary["attempt1_charged_s"])
        save()
        report()


def main():
    global fit,dev,dev_audio,codec,split_ok
    assert Path.cwd()==ROOT and Path(sys.executable)==PYTHON
    for k,v in ENV.items():
        assert os.environ.get(k)==str(v),k
    resume = sys.argv[1:]==["--finish-diagnostic"]
    assert resume or not Path("gpu_charge.jsonl").exists(), "Charge log already exists. Refusing a duplicate run."
    torch.manual_seed(200501)
    np.random.seed(200501)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    fit,dev = manifest_entries()
    split_ok = verify_split()
    assert split_ok, "Invalid partition. Refusing to open any audio."
    rows.extend(dict(utt_id=x["utt_id"],speaker_id=x["speaker_id"]) for x in dev)
    dev_audio = read_audio(dev)
    codec = EncodecModel.from_pretrained(CACHE/"models/encodec_24khz",local_files_only=True).eval().float()
    if resume:
        finish_diagnostic()
    else:
        run()


def verify_split():
    # Only the three authorized speaker arrays at their frozen byte ranges.
    groups = []
    with MANIFEST.open("rb",buffering=0) as f:
        for key,offset,size,n in (("fit_speakers",332,114,8),("dev_speakers",450,211,16),
                                  ("locked_confirm_speakers_unopened",665,228,16)):
            f.seek(offset)
            ids = json.loads(b"{"+f.read(size)+b"}")[key]
            assert isinstance(ids,list) and all(isinstance(s,str) for s in ids)
            assert len(set(ids))==len(ids)==n
            groups.append(set(ids))
    a,b,c = groups
    assert a=={u["speaker_id"] for u in fit} and b=={u["speaker_id"] for u in dev}
    ok = not (a & b or a & c or b & c)
    summary["split"].update(locked_speakers=len(c),fit_locked_overlap=len(a & c),
                            dev_locked_overlap=len(b & c),locked_overlap_check="PASS" if ok else "FAIL")
    return ok


if __name__=="__main__":
    main()
