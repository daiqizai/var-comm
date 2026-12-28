"""Train-only text models and band-separated speaker-held-out audio models."""
import hashlib
import io
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
from scipy.io import wavfile
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from estimators import counts

warnings.simplefilter("error", ConvergenceWarning)
DEV_SPEAKERS = ('george','jackson','lucas','nicolas')
DIGITS = dict(lt5=list(range(5)), even=list(range(0,10,2)),
              low4=list(range(4)), high4=list(range(6,10)))


def model():
    return LogisticRegression(C=1., solver='lbfgs', max_iter=1000, tol=1e-7)


def cut(scores):
    return np.quantile(scores,[.25,.5,.75],method="linear")


def quant(scores,thresholds,k):
    return np.searchsorted(thresholds if k==4 else thresholds[1:2],scores,side='right')


def texts(rows):
    x = [r['text'] for r in rows]
    tok = [z.split() for z in x]
    return dict(word=x,char=x,
                first=[' '.join(z[:(len(z)+1)//2]) for z in tok],
                second=[' '.join(z[(len(z)+1)//2:]) for z in tok])


def text_views(train,test,seed,bins,folder):
    dev = train is not None
    n = len(test)
    fold = np.zeros(n,int)
    if dev:
        intents = sorted({r['intent'] for r in train}-{'oos'})
        assert len(intents)==150 and len(train)==15095 and n==3100
        targets = {f'group{i+1:02}':intents[i*15:(i+1)*15] for i in range(10)}
        targets.update(in_scope=intents,first75=intents[:75])
        (folder/'targets.json').write_text(json.dumps(targets,indent=2)+'\n')
        for j,(fit,held) in enumerate(KFold(5,shuffle=True,random_state=seed).split(fold)):
            assert not np.intersect1d(fit,held).size
            fold[held] = j
        train_mats,vec = {},{}
        for name,docs in texts(train).items():
            kw = dict(analyzer='char',ngram_range=(3,5)) if name=='char' else dict(token_pattern=r'(?u)\b\w+\b')
            vec[name] = TfidfVectorizer(min_df=2,**kw)
            train_mats[name] = vec[name].fit_transform(docs)
        joblib.dump(vec,folder/'tfidf.joblib',compress=3)
    else:
        targets = json.loads((folder/'targets.json').read_text())
        vec = joblib.load(folder/'tfidf.joblib')
    assert {r['intent'] for r in test} <= set(targets['in_scope'])|{'oos'}
    mats = {name:vec[name].transform(docs) for name,docs in texts(test).items()}
    for target,group in targets.items():
        y = np.array([int(r['intent'] in group) for r in test])
        path = folder/(target+'.joblib')
        if dev:
            yt = np.array([int(r['intent'] in group) for r in train])
            fit = dict(models={},cuts={},tables={})
            for name in ['word','char','first','second','masked']:
                if name=='masked':
                    coef = abs(fit['models']['word'].coef_[0])
                    keep = np.sort(np.argsort(-coef,kind='stable')[(len(coef)+1)//2:])
                    fit['keep'] = keep
                    x = normalize(train_mats['word'][:,keep])
                else:
                    x = train_mats[name]
                clf = model().fit(x,yt)
                fit['models'][name] = clf
                fit['cuts'][name] = cut(clf.decision_function(x))
        else:
            fit = joblib.load(path)
        mats['masked'] = normalize(mats['word'][:,fit['keep']])
        scores = {name:clf.decision_function(mats[name]) for name,clf in fit['models'].items()}
        for view,left,right in [('redundant','word','char'),('positional','first','second'),
                                ('specialist','word','masked')]:
            for k in bins:
                s,t = [quant(scores[a],fit['cuts'][a],k) for a in (left,right)]
                if dev:
                    test_cells = counts(y,s,t,k,fold,5)
                    fit['tables'][view,k] = test_cells.sum(axis=0,keepdims=True)
                    table = test_cells.sum(axis=0,keepdims=True)-test_cells
                else:
                    table = fit['tables'][view,k]
                yield (target,view,k,y,s,t,fold,table)
        if dev:
            joblib.dump(fit,path,compress=3)


def acoustic(rows,root,allowed,register):
    speakers = tuple(sorted({r['speaker'] for r in rows}))
    assert speakers==allowed and len(rows)==len({r['file'] for r in rows})
    features = []
    for r in rows:
        digit,sp,idx = r['digit'],r['speaker'],r['idx']
        assert sp in allowed and digit in range(10) and isinstance(idx,int)
        name = f'{digit}_{sp}_{idx}.wav'
        assert name==r['file']
        path = root/name
        register(path)
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['sha256']
        sr,x = wavfile.read(io.BytesIO(raw))
        assert sr==8000 and x.ndim==1
        frames = np.lib.stride_tricks.sliding_window_view(x.astype(float)/32768.,200)[::80]
        power = abs(np.fft.rfft(frames*np.hanning(200),n=256))**2
        freq = np.fft.rfftfreq(256,1/sr)
        bands = []
        for lo in range(0,4000,250):
            mask = (freq>=lo)&(freq<(lo+250 if lo<3750 else 4001))
            energy = np.log(1e-12+power[:,mask].sum(axis=1))
            bands.extend([energy.mean(),energy.std()])
        features.append(bands)
    z = np.array(features)
    return z[:,:12],z[:,12:]


def speech_views(rows,features,bins,folder,dev):
    speakers = np.array([r['speaker'] for r in rows])
    sp = sorted(set(speakers))
    assert not dev or (len(rows)==2000 and all(sum(speakers==a)==500 for a in sp))
    for target,digits in DIGITS.items():
        path = folder/('speech_'+target+'.joblib')
        y = np.array([int(r['digit'] in digits) for r in rows])
        fold = np.array([sp.index(r) for r in speakers]) if dev else np.zeros(len(y),int)
        if dev:
            models = {}
            # The all-dev object is reserved exclusively for future confirmation.
            for j,hold in enumerate(sp+['confirm_only']):
                train = speakers!=hold
                if hold!='confirm_only':
                    assert set(speakers[train])==set(sp)-{hold} and np.array_equal(train,fold!=j)
                view = []
                for x in features:
                    clf = make_pipeline(StandardScaler(),model()).fit(x[train],y[train])
                    scores = clf.decision_function(x[train])
                    view.append((clf,cut(scores),scores))
                tables = {}
                for k in bins:
                    s,t = [quant(z,c,k) for _,c,z in view]
                    tables[k] = counts(y[train],s,t,k)[0]
                models[hold] = ([(clf,c) for clf,c,_ in view],tables)
            joblib.dump(models,path,compress=3)
        else:
            models = joblib.load(path)
        for k in bins:
            s,t = np.zeros((2,len(y)),int)
            tables = []
            for j,hold in enumerate(sp if dev else ['confirm_only']):
                held = fold==j
                pair,table = models[hold]
                for dest,x,(clf,c) in zip((s,t),features,pair):
                    dest[held] = quant(clf.decision_function(x[held]),c,k)
                tables.append(table[k])
            yield (target,'spectral',k,y,s,t,fold,np.stack(tables))
