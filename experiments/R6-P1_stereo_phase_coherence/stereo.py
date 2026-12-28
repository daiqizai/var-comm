import guard
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MAN = guard.ROOT.parents[1]/'rounds/R6/manifests'


def records(name):
    assert name in ('oi_r6_dev128','oi_r6_fit128','middlebury_eval3_q_dev8')
    return json.loads((MAN/(name+'.json')).read_text())['records']


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB')).copy()


def natural(fit=False):
    a,b = [records('oi_r6_'+s+'128') for s in ('fit','dev')]
    assert len(set(r['sha256'] for r in a+b)) == 256
    with ThreadPoolExecutor(10) as pool:
        return list(pool.map(rgb, [r['path'] for r in (a if fit else b)]))


def center(im):
    h,w = im.shape[:2]
    y,x = (h//16-4)*8, (w//16-4)*8
    assert min(y-42,x-42,h-y-160,w-x-192) >= 48
    return im[y-32:y+160,x-42:x+192]


def gray(t):
    return t[:,0]*.299 + t[:,1]*.587 + t[:,2]*.114


def box(x):
    return F.avg_pool2d(x,9,stride=1)


def refine(cost, low):
    i = cost.argmax(1,keepdim=True)
    a,b,c = [cost.gather(1,(i+j).clamp(0,cost.shape[1]-1)) for j in (-1,0,1)]
    dx = ((c-a)*.5/(2*b-a-c).clamp_min(1.e-7)).clamp(-.5,.5)
    return (low+i+dx*((i>0)&(i<cost.shape[1]-1))).squeeze(1)


def zncc(l,r,low=0,high=35,x=36,end=124,y=16,bottom=112,halo=4):
    # Right array starts at -halo. All candidates have full 9x9 support.
    start = x-4+halo-high
    assert start>=0 and end+4+halo-low <= r.size(-1)
    a = gray(l)[:,None,y-4:bottom+4,x-4:end+4]-.5
    b = gray(r)[:,None,y-4:bottom+4,start:end+4+halo-low]-.5
    ma,mb = box(a),box(b)
    sa,sb = (box(a*a)-ma.square()).clamp_min(1e-9).sqrt(), (box(b*b)-mb.square()).clamp_min(1e-9).sqrt()
    def shift(t,n):
        return t[:,0].unfold(-1,n,1).transpose(1,2)
    cross = box(a*shift(b,a.shape[-1]))
    cost = (cross-ma*shift(mb,ma.shape[-1]))/(sa*shift(sb,ma.shape[-1]))
    return refine(cost.flip(1),low)


def mono(m,l,r):
    return (l-r).square().mean((1,2,3)),m.percept(l,r)
