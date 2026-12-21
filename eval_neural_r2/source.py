from common import *
from arena_r1.codec_r1 import yuv
from s2_plh_codec_r2 import Header
def jobs():
    for s in ['xiph30','hd720']:
        for n in ds.names(s):
            for prog in (False,True):
                for q in (8,20,32,44,54,63):
                    yield s,n,prog,q
def path(j):
    return D/'rd'/('%s_%s_%d_%d.json'%j)
def i420(a):
    return np.stack(list(map(yuv,a.byte().permute(0,2,3,1).contiguous().cpu().numpy()))).reshape(len(a),-1).astype('float32')
class StreamCodec(S2PLHCodec):
    def stream(self,net,q,z,stages):
        if z is not None:self.first=z,stages
        else:
            z0,s=self.first
            self.mono=super().stream(net,q,z0,s+stages)
        return super().stream(net,q,z,stages)

@torch.no_grad()
def run(s,n,prog,q):
    _,x,gt=images(s,n)
    c=codec(tuple(gt.shape[-2:]),prog,cls=StreamCodec)
    gop=ds.SPECS[s][1]
    full,base,mb,sb,bb=[],[],[],[],[]
    for t,u in enumerate(x.split(1)):
        if t%gop==0:f=b=None
        p,tx=c.encode(u,f,q,split=1)
        f1=c.decode(*p,f)
        assert same(tx,f1)
        if not prog:
            mb.append(8*len(c.mono))
            mono=Header(int(f is None),0,0,0,q,0 if f is None else f.seq,0 if f is None else f.tag(0),0).pack()+c.mono
            assert same(f1,c.decode(mono,None,f))
        f=f1
        sb.append([len(v)*8 for v in p])
        if b is None:b=c.decode(p[0],None,b); size=len(p[0])
        else:
            pk,b=c.encode(u,b,q,k=1)
            size=len(pk[0])
        bb.append(size*8)
        full.append(pic(c,f))
        base.append(pic(c,b))
    orig=i420(gt)
    area=math.prod(c.size)
    def db(v):return 10*np.log10(65025/np.maximum(1e-10,np.mean(v**2,axis=1)))
    def quality(rec):
        rec=torch.cat(rec)
        y,u,v=map(db,np.split(orig-i420(rec),[area,5*area//4],axis=1))
        ps,ss,lpv=score(gt,rec).mean(0)
        return dict(psnr_y=y.mean(dtype=float),psnr_yuv611=((6*y+u+v)/8).mean(dtype=float),psnr_rgb=ps,ms_ssim=ss,lpips=lpv)
    def row(m,bits,vals,**extras):
        return dict(suite=s,name=n,method=('DCVC-RT-Prog_' if prog else 'DCVC-RT_')+m,qp=q,gop=gop,
             bpp=sum(bits)/area/len(gt),frame_bits=bits,**vals,**extras)
    a=quality(full)
    return ([] if prog else [row('Monolithic',mb,a)])+[row('Progressive_Full',list(map(sum,sb)),a,packet_bits=sb),
        row('Progressive_Base' if prog else 'Progressive_BaseMAP',bb,quality(base))]

if __name__=='__main__':
    for j in list(jobs())[int(sys.argv[1])::6]:
        if path(j).exists():continue
        start=time.monotonic()
        dump(path(j),run(*j))
        print(j,round(time.monotonic()-start,3),flush=True)
