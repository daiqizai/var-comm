import guard
import io
import hashlib
import json
import numpy as np
from scipy.io.wavfile import read
from guard import FSDD, save

SPEAKERS = ['george', 'jackson', 'lucas', 'nicolas']


def load_frames():
    frames = {s: [] for s in SPEAKERS}
    entries = json.loads((FSDD/'fsdd_dev_4spk_manifest.json').read_text())
    assert len(entries) == len({e['file'] for e in entries}) == 2000
    for e in entries:
        s = e['speaker']
        assert s in SPEAKERS and e['file'] == f"{int(e['digit'])}_{s}_{int(e['idx'])}.wav"
        buf = (FSDD/'free-spoken-digit-dataset-master/recordings'/e['file']).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == e['sha256']
        hz, x = read(io.BytesIO(buf))
        assert hz == 8000 and x.ndim == 1 and x.dtype == np.int16
        if len(x) >= 400:
            frames[s].extend(np.lib.stride_tricks.sliding_window_view(x,400)[::160])
    for s in SPEAKERS:
        x = np.asarray(frames[s], float)/32768
        z = x[:, -320:]
        z = z-z.mean(1,keepdims=True)
        ac = np.fft.irfft(abs(np.fft.rfft(z, 640))**2)
        voiced = (ac[:,0] > 320*.01**2) & (ac[:,25:101].max(1) > .4*ac[:,0])
        frames[s] = x[voiced]
    return frames


def fold(frames, test):
    train = [s for s in SPEAKERS if s != test]
    power = np.mean([np.mean(abs(np.fft.rfft(frames[s][:,-320:]*np.hanning(320),800))**2,
                                  axis=0) for s in train], axis=0)
    freq = int(10*(8+power[8:33].argmax()))
    ko = 1+round(2000/freq)
    age = np.arange(240)
    kernel = np.exp(-age/70+2j*np.pi*age*freq/8000)

    def modes(x):
        return [x[:,399-lag-age] @ kernel for lag in (0,1,ko)]

    y,f,o = modes(np.vstack([frames[s] for s in train]))
    v,g,h = modes(frames[test])
    Y = np.c_[y.real,y.imag]
    V = np.c_[v.real,v.imag]
    direction = f.real @ Y
    direction /= np.linalg.norm(direction)
    scale = np.std(Y @ direction)

    def local(target):
        return np.clip(np.floor((target@direction)/scale*8), -32,31) + .5

    def losses(x,u):
        Z = np.c_[np.ones(len(Y)), np.sign(x.real), local(Y)]
        T = np.c_[np.ones(len(V)), np.sign(u.real), local(V)]
        return np.array([np.sum((V-T[:,:n] @ np.linalg.lstsq(Z[:,:n],Y,rcond=None)[0])**2)
                         for n in (2,3)]) / np.sum((V-Y.mean(0))**2)

    c = losses(f,g)-losses(o,h)
    sweep = [(1-p)*c[0]+p*c[1] for p in [.01,.1,.3,.5,.7,.9,.995]]
    return dict(speaker=test, train=train, voiced_frames=len(v), hz=freq, kO=ko,
                contrast=sweep, flip=bool(sweep[0]<0<sweep[-1]))


if __name__ == '__main__':
    frames = load_frames()
    rows = [fold(frames,s) for s in SPEAKERS]
    save('stage_b_fsdd_smoke.json', dict(scope='4-speaker smoke test only, no population inference',
         files=2000, p=[.01,.1,.3,.5,.7,.9,.995], rows=rows))
    guard.done = True
