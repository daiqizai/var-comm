import guard
import hashlib
from common import *
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

MANIFEST=Path('../../rounds/R6/manifests/tum_rgbd_dev5.json')
TRAJ=json.loads(MANIFEST.read_text())['trajectories']
GRID=np.indices((120,160))
IDS=np.arange(19200).reshape(120,160)
TILE=(GRID[0]//20*8+GRID[1]//20).ravel()
FRAMES={}
EPISODES=[(t,burst,i,p,m) for t in range(5) for burst in range(3)
          for i in range(10,20) for p in range(2) for m in range(1 if p else 4)]

def load(s):
    FRAMES.clear()
    depth_stats=[]
    for t,tr in enumerate(TRAJ):
        frames=tr['frames']
        assert len(frames)==60 and tr['trajectory_id'].startswith('rgbd_dataset_freiburg')
        intr=tr['intrinsics']
        rays=np.stack([(GRID[1]*4+2-intr['cx'])/intr['fx'],
                       (GRID[0]*4+2-intr['cy'])/intr['fy'],np.ones_like(GRID[0])],2)
        root=Path(frames[0]['depth_path']).parents[1]
        truth=np.loadtxt(root/'groundtruth.txt')
        for i,f in enumerate(frames):
            path=Path(f['depth_path'])
            assert path.parents[1]==root and root.name==tr['trajectory_id']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==f['sha256']
            with Image.open(path) as im:
                raw=np.asarray(im)[2::4,2::4].astype(np.int32)
                assert intr['depth_factor']==5000
                z=raw/5000.*s
            pose=truth[np.argmin(abs(truth[:,0]-f['timestamp'])),1:]
            assert np.array_equal(pose,f['gt_pose_t_qxyzw'])
            rot=Rotation.from_quat(pose[3:]).as_matrix()
            # Earlier map packets use this fixed depth grid. Compute normals
            # entirely within each tile, so erased pixels never enter a derivative.
            pts=rays*z[...,None]
            dx=pts[1:-1,2:]-pts[1:-1,:-2]
            dy=pts[2:,1:-1]-pts[:-2,1:-1]
            cross=np.cross(dx,dy)
            keep=(raw>=1500)&(raw<=27500)
            for bits in [8,10,12]:
                levels=(1<<bits)-1
                zq=.3+np.rint((raw[keep]-1500)*levels/26000)*5.2/levels
                mm=(zq-z[keep]/s)*1000
                depth_stats.append((s,t,i,bits,len(mm),mm@mm,abs(mm).max()))
            for a in (0,1):
                keep &= (GRID[a]%20!=0)&(GRID[a]%20!=19)
                for d in (-1,1):
                    keep &= abs(raw-np.roll(raw,d,a))<225
            keep[1:-1,1:-1]&=np.linalg.norm(cross,axis=2)>1e-10*s*s
            ix=IDS[keep]
            normals=unit(cross[keep[1:-1,1:-1]])
            FRAMES[t,i]=(ix,pts[keep],normals,rot,pose[:3]*s,rays.reshape(-1,3))
    assert len(FRAMES)==300
    return depth_stats

def episode(key,s,training=False):
    t,burst,frame,p,m=key
    i=burst*20+frame
    seed=10000*t+100*i+10*p+77
    rng=np.random.default_rng(seed)
    ix,xyz,n,r,gt,rays=FRAMES[t,i]
    # Equal chance for each eligible grid pixel. Source normals stay at TX.
    take=rng.choice(len(ix),200,replace=False)
    pix=ix[take]
    j=rows(xyz[take],n[take],s,.025*s)
    def jitter(a,b):
        return unit(rng.normal(size=3))*rng.uniform(a,b)
    rot=r@Rotation.from_rotvec(jitter(2,4)*np.pi/180).as_matrix()
    pos=gt+r@jitter(.03,.06)*s
    # Work in the initial camera coordinate system.
    target=(gt-pos)@rot
    truth=rot.T@r
    hist=np.random.default_rng(seed+1+m)
    prior=np.sort(hist.choice(np.arange(i-8,i),4,replace=False))
    cloud=[]
    info=[]
    masks=[]
    expected=I.copy()
    # Without acknowledgements the sender can still replay all eight
    # attempted views under the known marginal delivery probability.
    for k in (range(i-8,i) if training else prior):
        coords,q,nq,rq,tq,_=FRAMES[t,k]
        q=(q@rq.T+tq-pos)@rot
        nq=nq@rq.T@rot
        a=rows(q,nq,s,.04*s)
        if training:
            expected+=.3*(a.T@a)/1000
            if k not in prior:
                continue
        tile=TILE[coords]
        active=hist.random(48)>.4
        keep=active[tile]
        cloud.append(np.c_[q[keep],nq[keep]])
        # Correlated map, fixed effective weight of one independent row per
        # 1000 retained samples. These tiles can also be replayed by the TX.
        v=np.array([z.T@z for z in np.split(a[np.argsort(tile)],np.cumsum(np.bincount(tile,minlength=48))[:-1])])
        info.append(v/1000)
        masks.append(active)
    info=np.concatenate(info)
    mask=np.concatenate(masks)
    h=I+info[mask].sum(0)
    if training:
        aug=(hist.random((24,len(info)))>.4).astype(float)
        aug[0]=mask
        return h,j,I+(aug@info.reshape(len(info),36)).reshape(-1,6,6),expected
    ack=I+np.einsum('i,ijk->jk',mask.astype(float),info)
    np.testing.assert_allclose(ack,h,rtol=1e-11,atol=1e-11)
    return dict(pix=pix,z=xyz[take,2],rays=rays,j=j,h=h,ack=ack,
                target=target,truth=truth,map=np.concatenate(cloud),prior=prior,loss=1-mask.mean())

def layouts(f):
    # Every point count with average depth in [8,13), refining the first r.
    return range((f-6)//29+1,(f-6)//24+1)

def packet(d,idx,f,s):
    k=len(idx)
    base,r=divmod(f-6-16*k,k)
    assert 8<=base<=12
    bits=base+(np.arange(k)<r).astype(int)
    pix=d['pix'][idx]
    levels=(1<<bits)-1
    ticks=np.rint(d['z'][idx]/s*5000).astype(int)
    z=np.rint((ticks-1500)*levels/26000).astype(int)
    assert (pix<19200).all() and (z>=0).all() and (z<=levels).all()
    # Fixed-width fields, packed into integer words. Header carries point count.
    words=((pix<<(bits+1))|(z<<1)|1)
    assert k<64 and 6+16*k+bits.sum()==f
    coord=words>>(bits+1)
    depth=.3+5.2*((words>>1)&levels)/levels
    assert (words&1).all()
    return d['rays'][coord]*(depth*s)[:,None]

def icp(d,packets,s):
    # Receiver sees decoded positions only. No source normals or validity oracle.
    M=d['map']
    tree=cKDTree(M[:,:3])
    batch=len(packets)
    x=np.zeros((batch,max(map(len,packets)),3))
    valid=np.zeros(x.shape[:2],bool)
    for i,q in enumerate(packets):
        x[i,:len(q)]=q
        valid[i,:len(q)]=True
    R=np.broadcast_to(I[:3,:3],(batch,3,3))
    t=np.zeros((batch,3))
    failed=np.zeros(batch,bool)
    for it in range(5):
        y=x@T(R)+t[:,None,:]
        dist,ix=tree.query(y,distance_upper_bound=.18*s,workers=1)
        good=valid & (ix<len(M))
        matched=M[np.minimum(ix,len(M)-1)]
        n=matched[:,:,3:]
        res=((y-matched[:,:,:3])*n).sum(2)/(.025*s)
        w=good/np.maximum(1,np.abs(res))
        jac=rows(y,n,s,.025*s)
        jt=T(jac*w[:,:,None])
        # Levenberg damping in prior coordinates. Freeze underconstrained fits.
        delta=np.linalg.solve(jt@jac+I,-jt@res[:,:,None])[...,0]
        failed |= good.sum(1)<6
        delta[failed]=0
        dr=Rotation.from_rotvec(.05*delta[:,:3]).as_matrix()
        R=dr@R
        t=(dr@t[:,:,None])[...,0]+.05*s*delta[:,3:]
    err=np.linalg.norm(t-d['target'],axis=1)*100/s
    angle=Rotation.from_matrix(T(R)@d['truth']).magnitude()*180/np.pi
    return np.c_[err,angle,(err>10)|failed,failed,good.sum(1)]
