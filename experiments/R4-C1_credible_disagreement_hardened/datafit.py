from seal import *
from time import perf_counter as clock
from collections import defaultdict,Counter
import csv,io,pickle
import numpy as np
from scipy.special import expit,softmax
from scipy.optimize import minimize_scalar
from scipy.fft import dct
from scipy.io import wavfile
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer,TfidfVectorizer
from sklearn.pipeline import make_pipeline,FeatureUnion
from sklearn.svm import LinearSVC,SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
SEED=20261228
def dump(name,obj):
    with open(name+'.pkl','wb') as f:pickle.dump(obj,f,protocol=5)
def norm(t):return re.sub(r'[^a-z0-9]+',' ',t.lower()).strip()
def inputs():
    rows=json.load(open(TRAIN)); manifest=json.load(open(META))
    assert len(rows)==15044 and sha(TRAIN)==manifest['files']['train_v2']['sha256']
    assert not any(manifest['pairwise_norm_intersections'].values())
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[norm(r['text'])].append(i)
    assert len(groups)==manifest['files']['train_v2']['unique_norm_keys']==15017
    intents=sorted({r['intent'] for r in rows}-{'oos'})
    labels={k:i%2 for i,k in enumerate(intents)}
    labels['oos']=-1
    assert len(intents)==150
    keys=list(groups)
    strata=[labels[rows[groups[k][0]]['intent']] for k in keys]
    a,b=train_test_split(keys,test_size=.2,stratify=strata,random_state=SEED)
    assert not set(a)&set(b)
    with open('split.csv','w') as f:
        w=csv.writer(f);w.writerow(['index','group_sha','partition','label'])
        for part,keys0 in [('model_train',a),('cal_fit',b)]:
            for k in keys0:
                for i in groups[k]:w.writerow([i,hashlib.sha256(k.encode()).hexdigest(),part,labels[rows[i]['intent']]])
    data=lambda part:[rows[i] for k in part for i in groups[k]]
    return data(a),data(b),labels,set(groups)
def development(keys):
    m=json.load(open(META))['files']['dev_val']
    assert sha(DEV)==m['sha256']
    rows=json.load(open(DEV))
    k={norm(r['text']) for r in rows}
    assert len(k)==len(rows)==3100 and not keys.intersection(k)
    return rows
def arrays(rows,labels):
    return ([r['text'] for r in rows],np.array([labels[r['intent']] for r in rows]),
            np.array([r['intent'] for r in rows]))
def temp(score,y):
    def obj(t):
        if score.ndim==1:return np.logaddexp(0,(1-2*y)*score/t).mean()
        return -np.log(softmax(score/t,axis=1)[np.arange(len(y)),y]+1e-30).mean()
    return float(minimize_scalar(obj,bounds=(.015,20),method='bounded').x)
def vector(k):
    if isinstance(k,int):
        return make_pipeline(HashingVectorizer(analyzer='char',ngram_range=(3,5),n_features=k,
                           alternate_sign=False,norm=None),TfidfTransformer(sublinear_tf=True))
    w=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    if k=='remote':return w
    return FeatureUnion([('word',w),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),
                                                              min_df=2,sublinear_tf=True))])
def fittext(rows,labels):
    x,y,intents=arrays(rows,labels)
    models={}
    for k in [128,512,2048,'remote','full']:
        print('training',k,flush=True)
        vec=vector(k); data=vec.fit_transform(x)
        svm=lambda:LinearSVC(C=2,dual=True,random_state=SEED,max_iter=2500)
        binary=svm().fit(data[y>=0],y[y>=0])
        novelty=LinearSVC(C=1,class_weight='balanced',random_state=SEED,dual=True).fit(data,y<0)
        intent=svm().fit(data[y>=0],intents[y>=0]) if k=='full' else None
        models[k]=(vec,binary,novelty,intent)
    dump('text_models',(models,labels))
    return models
def textscore(rows,models,labels,T=None):
    x,y,l=arrays(rows,labels); s={};timing={}
    fit=T is None
    if fit:T={}
    for k,(vec,binary,novelty,intent) in models.items():
        t=clock();a=vec.transform(x);trans=clock()-t
        t=clock();raw=binary.decision_function(a)
        timing[str(k)]=(trans+clock()-t)*1000/len(x)
        if fit:T[k]=temp(raw[y>=0],y[y>=0])
        s[k]=raw/T[k]
        t=clock();z=novelty.decision_function(a)
        timing['o'+str(k)]=(trans+clock()-t)*1000/len(x)
        if fit:T['o'+str(k)]=temp(z,(y<0).astype(int))
        s['o'+str(k)]=z/T['o'+str(k)]
        if intent is not None:
            t=clock();scores=intent.decision_function(a)
            if fit:T['verify']=temp(scores[y>=0],np.searchsorted(intent.classes_,l[y>=0]))
            p=softmax(scores/T['verify'],axis=1)
            s['v']=(p@np.array([labels[j] for j in intent.classes_])>.5).astype(int)
            timing['v']=(trans+clock()-t)*1000/len(x)
            # Independent verifier view of novelty using max intent evidence.
            s['ov']=-scores.max(1)
    return (s,y,l),T,timing

def acoustic(data):
    sr,s=wavfile.read(io.BytesIO(data))
    assert sr==8000
    x=s.astype(float); x=x/(np.max(abs(x))+1e-10)
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,(100,100)),200)[::80]
    f=np.fft.rfftfreq(256,1/sr)
    mag=abs(np.fft.rfft(frames*np.hanning(200),256))+1e-9
    w=mag/mag.sum(1,keepdims=True)
    mel=700*(10**(np.linspace(0,np.log10(1+4000/700),28))-1)
    banks=np.array([np.maximum(0,np.minimum((f-a)/(b-a),(c-f)/(c-b))) for a,b,c in zip(mel,mel[1:],mel[2:])])
    power=np.log((mag**2)@banks.T+1e-7)
    mf=dct(power,norm='ortho')[:,:14]
    delta=np.gradient(mf,axis=0)
    center=w@f
    stats=np.stack([center,np.sqrt((w*(f-center[:,None])**2).sum(1)),
        f[(w.cumsum(1)>.85).argmax(1)],np.exp(np.log(mag).mean(1))/mag.mean(1),
        (np.diff(frames>0,axis=1)!=0).mean(1)],1)
    def pool(a,k):
        return np.concatenate([z for h in np.array_split(a,k) for z in [h.mean(0),h.std(0)]])
    rich=np.column_stack([mf,delta,np.gradient(delta,axis=0),stats])
    local=np.r_[len(x),pool(np.column_stack([stats[:,4],np.sqrt((frames**2).mean(1))])[:max(4,len(frames)//3)],2)]
    remote=pool(power[len(power)//3:,3:],4)
    return local,remote,np.r_[pool(rich,4),pool(rich,1),len(x)]
def soundbank(limit=None):
    m=json.load(open(SPEECH));assert len(m)==2000 and Counter(r['speaker'] for r in m)==dict.fromkeys(SPK,500)
    assert len(set(r['file'] for r in m))==2000
    start=clock();features=[]
    for row in m[:limit]:
        assert row['file']==f"{row['digit']}_{row['speaker']}_{row['idx']}.wav"
        data=permit(row['file']).read_bytes()
        assert hashlib.sha256(data).hexdigest()==row['sha256']
        features.append(acoustic(data))
    return list(map(np.array,zip(*features))),np.array([r['speaker'] for r in m]),np.array([r['digit'] for r in m]),(clock()-start)*1000/len(features)
def fold(bank,sp):
    X,S,D,ms=bank
    a,b=train_test_split(np.where(S!=sp)[0],random_state=SEED,test_size=.2,stratify=np.char.add(S[S!=sp],D[S!=sp].astype(str)))
    h=np.where(S==sp)[0]
    assert not set(S[h])&set(S[np.r_[a,b]]) and not set(a)&set(b)
    outputs=[];models=[];times=[]
    for j,est in enumerate([LogisticRegression(max_iter=500),SVC(C=6),SVC(C=8),
                            LogisticRegression(max_iter=600),MLPClassifier((96,),max_iter=350,random_state=SEED)]):
        features=X[min(j,2)]
        y=D%2 if j<2 else D
        model=make_pipeline(StandardScaler(),est).fit(features[a],y[a])
        def score(idx):
            if j==4:return np.log(model.predict_proba(features[idx])+1e-15)
            return model.decision_function(features[idx])
        z=score(b);T=temp(z,y[b]);t=clock();test=score(h);times.append((clock()-t)*1000/len(h))
        outputs.append(np.concatenate([z,test])/T)
        models.append((model,T))
    dump('speech_'+sp,(a,b,h,models))
    pred=np.mean([softmax(z,axis=1)[:,1::2].sum(1) for z in outputs[2:]],0)>.5
    data=np.stack([D[np.r_[b,h]]%2,*outputs[:2],pred],1)
    return data[:len(b)],data[len(b):],dict(features=ms,local=times[0],remote=times[1],v=sum(times[2:]))
