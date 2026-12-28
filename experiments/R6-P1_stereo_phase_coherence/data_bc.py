import guard
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import ndimage as ndi
from stereo import rgb, records, natural, center

Y,X = slice(4,124),slice(51,108)


def luminance(x):
    return (x.astype('f') @ np.array([.299,.587,.114],'f'))/255.


def global_match(left,right):
    # Full-frame source-only ZNCC. For each pixel discard disparities
    # for which any right support would fall outside the image.
    def box(x):
        return ndi.uniform_filter(x,9)
    a,b = [luminance(im)-.5 for im in (left,right)]
    ma,mb = box(a),box(b)
    sa,sb = [np.maximum(box(x*x)-m*m,1e-8)**.5 for x,m in [(a,ma),(b,mb)]]
    score = np.full_like(a,-2)
    disp = np.zeros_like(a)
    for d in range(161):
        c = (box(a[:,d:]*b[:,:a.shape[1]-d])-ma[:,d:]*mb[:,:a.shape[1]-d])/(sa[:,d:]*sb[:,:a.shape[1]-d])
        c[:,:4] = -2
        keep = c>score[:,d:]
        disp[:,d:][keep] = d
        np.maximum(score[:,d:],c,out=score[:,d:])
    return disp


def scene(r):
    name = r['physical_scene_id']
    left,right = rgb(r['im0']),rgb(r['im1'])
    h,w = left.shape[:2]
    with open(r['disp0GT'],'rb') as f:
        assert f.readline().strip()==b'Pf'
        assert list(map(int,f.readline().split()))==[w,h]
        endian = '<' if float(f.readline())<0 else '>'
        gt = np.frombuffer(f.read(),endian+'f4').reshape(h,w)[::-1].copy()
    mask = (rgb(r['mask0nocc'])[:,:,0]==255)&np.isfinite(gt)
    gt[~np.isfinite(gt)] = -999
    calib = dict(line.split('=',1) for line in Path(r['im0']).with_name('calib.txt').read_text().splitlines() if '=' in line)
    f = float(calib['cam0'][1:].split()[0])
    scale = 1000/(f*float(calib['baseline']))
    grad = abs(np.gradient(luminance(left),axis=1))
    edge = np.zeros_like(mask)
    for axis in (0,1):
        hit = (abs(gt-np.roll(gt,1,axis))>2)&(gt>=0)&(np.roll(gt,1,axis)>=0)
        if axis:
            hit[:,0]=False
        else:
            hit[0]=False
        edge |= hit|np.roll(hit,-1,axis)
    edge = ndi.distance_transform_edt(~edge)<=3
    full = global_match(left,right)
    choices = []
    for y in range(32,h-159,8):
        for x in range(32,w-159,8):
            crop = np.s_[y:y+128,x:x+128]
            m = mask[crop][Y,X]
            if mask[crop].mean()<.6 or m.mean()<.6:
                continue
            coarse = np.median(full[crop][::3,::3])
            off = min(120,8*int(coarse//8))
            if x-off<42:
                continue
            v = gt[crop][Y,X][m]-off
            if v.min()>=-16 and v.max()<=47:
                choices.append((y,x,off))
    pts = np.asarray(choices)
    print(name,len(pts),flush=True)
    assert len(pts)>=8
    dist = np.ones(len(pts))*1e8
    selected = []
    for _ in range(8):
        y,x,off = pts[dist.argmax()]
        dist = np.minimum(dist,((pts[:,0]-y)**2+(pts[:,1]-x)**2))
        crop = np.s_[y:y+128,x:x+128]
        m = mask[crop][Y,X]
        tex = grad[crop][Y,X]
        masks = np.stack([m,m&(tex>=np.median(tex[m])),m&edge[crop][Y,X]])
        selected.append((name,y,x,off,scale,left[y-32:y+160,x-32:x+160],
                         right[y-32:y+160,x-off-42:x-off+160],
                         gt[crop][Y,X],masks))
    return selected


def real():
    can = [r for r in records('middlebury_eval3_q_dev8') if r['is_canonical'] is True]
    assert len(can)==8
    with ThreadPoolExecutor(6) as pool:
        rows = sum(pool.map(scene,can),[])
    return [np.stack(a) for a in zip(*rows)]


def synthetic(fit=False):
    rows = []
    for i,im in enumerate(natural(fit)):
        h,w = im.shape[:2]
        for j in range(16 if fit else 8):
            d = (i*7+j)%32
            if fit:
                y = round((h-192)*(j//4)/3)
                x = round((w-234)*(j%4)/3)
                pair = im[y:y+192,x:x+234]
            else:
                pair = center(im)
            rows.append((i,d,pair[:,:, :]))
    idx,d,images = map(np.stack,zip(*rows))
    return idx,d,images[:,: ,10:202],np.stack([a[:,v:v+202] for a,v in zip(images,d)])


if __name__=='__main__':
    rows = real()
    print([a.shape for a in rows],rows[8].sum((2,3)).reshape(8,8,3).sum(1))
