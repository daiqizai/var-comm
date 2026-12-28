import guard
import hashlib
import json
import numpy as np


def data():
    m = json.loads(guard.HAR.read_text())
    assert m['dataset_id'] == 'UCIHAR-DEV21' and m['participant_overlap_with_confirm9'] == 0
    base = guard.CACHE/'datasets_r7/uci_har/UCI HAR Dataset/train'
    assert str(base/'subject_train.txt') == m['subject_file']
    assert str(base/'y_train.txt') == m['y_file']
    ids = np.loadtxt(m['subject_file'],dtype=int)
    act = np.loadtxt(m['y_file'],dtype=int)
    assert sorted(set(ids)) == m['participants'] and set(act) == set(range(1,7))
    folds = np.array([m['fold_assignment_7fold_lopo'][str(i)] for i in ids])
    axes = []
    for kind in ('body_acc','total_acc','body_gyro'):
        for axis in 'xyz':
            key = kind+'_'+axis
            path = base/'Inertial Signals'/(key+'_train.txt')
            assert str(path) == m['inertial_files'][key]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == m['inertial_sha256'][key]
            axes.append(np.loadtxt(path))
    x = np.stack(axes,axis=2)
    assert x.shape == (7352,128,9) and np.isfinite(x).all()
    return x,ids,act,folds


def normalized(x,w):
    mu = w @ x
    return (x-mu)/np.sqrt(np.maximum(w @ ((x-mu)**2),1e-12))


def bank(x,w):
    """Eight spatial PCs, four complex causal demodulators per PC."""
    tr = w>0
    cov = np.einsum('i,ijk,ijl->kl',w[tr],x[tr],x[tr],optimize=True)/128
    pcs = np.linalg.eigh(cov)[1][:,::-1][:,:8]
    z = x @ pcs
    power = np.einsum('i,ijk->jk',w[tr],
                      abs(np.fft.rfft(z[tr]*np.hanning(128)[None,:,None],256,axis=1))**2)
    hz = np.fft.rfftfreq(256,1/50)
    freqs = []
    for lo,hi in [(0.7,1.5),(1.5,2.5),(2.5,4.5),(4.5,8)]:
        bins = np.where((hz>=lo)&(hz<hi))[0]
        freqs.append(hz[bins[power[bins].argmax(0)]])
    freq = np.stack(freqs,axis=1)
    age = np.arange(48)
    kernel = np.exp((-1/10+2j*np.pi*freq[:,:,None]/50)*age)
    # z[127-k-age], never circular, no bidirectional filtering.
    history = np.lib.stride_tricks.sliding_window_view(z[:,::-1,:],48,axis=1)[:,:26]
    states = np.stack([np.ascontiguousarray(history[:,:,i]) @ kernel[i].T
                       for i in range(8)],axis=2).reshape(len(x),26,32)
    return states.real,states[:,0].imag,freq.ravel().tolist()


def physical(x):
    # Four disjoint blocks. One 32-D update at the end of the window.
    anchors = np.array([31,63,95,127])
    axes = (np.arange(8)[None,:]+np.arange(4)[:,None])%9
    time = anchors[None,:,None]-np.arange(26)[:,None,None]
    return x[:,time,axes].reshape(len(x),26,32)


def features(x,w,raw):
    mu = w @ x.mean(1)
    x = (x-mu)/np.sqrt(w @ ((x-mu)**2).mean(1))
    if raw:
        hist,quad,hz = physical(x),None,[]
    else:
        hist,quad,hz = bank(x,w)
    Y = normalized(hist[:,0],w)
    X = normalized(hist[:,1:].reshape(len(x),-1),w).reshape(len(x),25,32)
    dot = lambda u,v: np.einsum('i,ij,ij->j',w,u,v)
    # Incremental single-mode R^2 given lag 1.
    F = X[:,0]
    def increment(O):
        innovation = O-F*dot(F,O)
        return np.mean(dot(Y,innovation)**2/(dot(innovation,innovation)+1e-8))
    ko = max(range(10,16),key=lambda k: increment(X[:,k-1]))
    O = X[:,ko-1]

    def sensor(lag):
        if raw:
            # Four corresponding physical axes per block, sampled twice.
            score = dot(Y,lag).reshape(4,8)**2
            take = (np.argsort(-score,axis=1)[:,:4]+8*np.arange(4)[:,None]).ravel()
            A = np.c_[Y[:,take],F[:,take]]
            orientation = take.tolist()
        else:
            # Whiten the quadrature against the real component, then project
            # onto the lag's fitted prediction direction in that plane.
            Q = normalized(quad-Y*dot(Y,quad),w)
            angle = np.arctan2(dot(Q,lag),dot(Y,lag))
            A = Y*np.cos(angle)+Q*np.sin(angle)
            orientation = angle.tolist()
        codes = np.clip(np.floor(8*A),-32,31)
        return normalized(codes,w),orientation

    af,df = sensor(F)
    ao,do = sensor(O)
    return Y,X,ko,af,ao,dict(frequencies=hz,AF=df,AO=do,kF=1,kO=ko)
