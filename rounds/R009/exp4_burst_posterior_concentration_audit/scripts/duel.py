from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
from data import fronts
from masks import packets
from metrics import score,reduce_metrics
from wire import (layout,encode,summary,desummary,witness,frame,receive,filter_list,
                  block,facts,readblock,STEPS,CENTER,level)

BASE = 'Base_DeltaZstd_RS_'
W = 'HSMM_List_LinearWitness_K'
CONTROL = 'Shuffled_Witness_Control'
SUMMARY = 'Explicit_EventSummaryHeader_3xRS'
JOINT = 'Explicit_JointSummary_RS'
METHODS = (BASE+'MAP',BASE+'MMSE',W+'1',W+'5',CONTROL,SUMMARY,JOINT)


def impose(mode,y,ev):
    # Realize the decoded triples deterministically. Keep received samples
    # when consistent. Place an unseen maximum at the first missing wet hour.
    v = mode.copy()
    r = v[:,3]
    r[r>=1]=0
    for a,d,p in ev:
        obs = y[a:a+d,3]
        seg = r[a:a+d]
        seg[:] = np.clip(np.nan_to_num(obs,nan=1.),1,p/4)
        if seg.max()<p/4:
            missing = np.flatnonzero(np.isnan(obs))
            seg[missing[0] if len(missing) else 0] = p/4
    return v


def duel(model,windows,rng):
    refs = [facts(x) for st,s,x in windows]
    # The sender's public code supports 15 primary events. Fail closed on overflow.
    assert max(map(len,refs))<=15
    count = len(windows)
    station = defaultdict(Counter)
    codec = Counter()
    trials = {}
    for budget in (256,384,512,768):
        b = budget//64
        masks = {c:packets(rng,count,b,c=='GE') for c in ('iid','GE')}
        for c,m in masks.items():
            assert m.mean()==.2
            trials[str(budget)+'_'+c] = dict(total=int(m.size),erased=int(m.sum()),
                      bad_to_good=int((m[:,:,:-1]&~m[:,:,1:]).sum()),
                      bad_exposures=int(m[:,:,:-1].sum()))
        witnesses = [witness(ev,rng) for ev in refs]
        order = rng.permutation(count)
        shuffle = np.empty(count,int)
        shuffle[order] = np.roll(order,1)
        assert np.all(shuffle!=np.arange(count))
        for j,(st,s,x) in enumerate(windows):
            ref,front = refs[j],fronts(x)
            primary,joint = summary(ref),summary(ref,front)
            assert desummary(primary[0][:primary[1]],False)[0]==ref
            assert np.array_equal(desummary(joint[0][:joint[1]],True)[1],front)
            frames = {}
            for mode,(side,meta) in [(0,(b'',0)),(1,witnesses[j]),(1,witnesses[shuffle[j]]),
                                    (2+int(len(primary[0])>48),primary),(4+int(len(joint[0])>48),joint)]:
                ns = len(side)//48+2 if side else 0
                pos,n,k = layout(b,ns)
                base = []
                if k:
                    data = [block(x,k,i) for i in range(k)]
                    for i,p in enumerate(data):
                        ids,v = readblock(p,k,i)
                        assert np.array_equal(v[:,:3],np.rint(x[ids,:3]-CENTER[:3])+CENTER[:3])
                        assert np.array_equal(v[:,3]*4,level(x[ids,3]))
                        codec[['bitpack','rle','zlib','zstd'][p[3]]] += 1
                    base = encode(data,n,mode,0,k)
                pk = frame(base,side,mode,meta)
                assert len(pk)==b and sum(map(len,pk))==budget
                frames[len(frames)] = (pk,ns)
            cache,measured = {},{}
            for channel,panel in masks.items():
                for lost in panel[j]:
                    for f,(pk,ns) in frames.items():
                        got = [p for p,drop in zip(pk,lost) if not drop]
                        y,side,meta = receive(got,b)
                        key = y.tobytes()
                        if key not in cache:
                            mode,mm,_,_,seq = model.infer(y,64 if f in (1,2) else 1)
                            cache[key] = [mode,mm,model.candidates(y,seq)]
                        mode,mm,cands = cache[key]
                        if f in (1,2) and len(cands)==1:
                            seq = model.infer(y,64)[4]
                            cands = cache[key][2] = model.candidates(y,seq)
                        choices,aux = [],None
                        extra = Counter(base_packets=b-ns,side_packets=ns,side_ok=int(side is not None),
                                 received_hours=int(np.isfinite(y[:,3]).sum()),wire_bytes=budget,
                                 lost=int(lost.sum()),nonempty=int(bool(ref)))
                        if f==0:
                            choices = [(BASE+'MAP',mode,facts(mode)),(BASE+'MMSE',mm,facts(mm))]
                        elif f<=2:
                            alive = cands if side is None else filter_list(cands,side,meta)
                            extra.update(dict(L_coverage=int(ref in cands),survivors=len(alive),
                                              no_survivor=int(not alive)))
                            pred = alive[0] if alive else cands[0]
                            rx = impose(mode,y,pred)
                            choices = [(CONTROL if f==2 else W+'1',rx,pred)]
                            if f==1: choices.append((W+'5',rx,pred))
                        else:
                            extra['summary_bytes'] = primary[1] if f==3 else joint[1]
                            if side is None:
                                pred = cands[0]
                            else:
                                pred,aux = desummary(side,f==4)
                                assert pred==ref
                                if f==4: assert np.array_equal(aux,front)
                            choices = [(SUMMARY if f==3 else JOINT,impose(mode,y,pred),pred)]
                        for name,rx,pred in choices:
                            short = alive[:5] if name==W+'5' else [pred]
                            stamp = (key,pred,name==BASE+'MMSE',name==BASE+'MAP',aux is not None)
                            if stamp not in measured:
                                measured[stamp] = score(x,ref,front,rx,pred,fronts(rx) if aux is None else aux)
                            acc = station[budget,channel,name,st]
                            acc.update(measured[stamp])
                            acc.update(extra)
                            acc.update(dict(coverage=int(ref in short),list_length=len(short),
                                            coverage_nonempty=int(ref in short and bool(ref))))
        print('completed budget',budget,flush=True)
    rows,sweep = [],[]
    for (b,c,m,st),acc in sorted(station.items()):
        rows.append(dict(budget=b,channel=c,method=m,station=st,**reduce_metrics(acc)))
    for b,c,m in sorted({idx[:3] for idx in station}):
        rr = [r for r in rows if (r['budget'],r['channel'],r['method'])==(b,c,m)]
        assert len(rr)==32
        vals = {key:float(np.mean([r[key] for r in rr if r[key] is not None]))
                if any(r[key] is not None for r in rr) else None for key in rr[0]
                if key not in ('budget','channel','method','station','windows','true','pred','exact',
                                'tol','temporal','onset','jump_true','jump_pred','jump_tp')}
        sweep.append(dict(budget=b,channel=c,method=m,stations=32,windows=sum(r['windows'] for r in rr),**vals))
    return rows,sweep,dict(codec_selection=dict(codec),masks=trials)
