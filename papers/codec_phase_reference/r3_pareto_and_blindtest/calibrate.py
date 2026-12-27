from base import *
assert not (C/'lock.json').exists()
p=Projection()
train=load(SWIN_DATA/'train.pt')
data=load(SWIN_DATA/'coco.pt')
assert data['ids']==train['ids']==p.ids.tolist()
out={}
for db in (4,7,10,1):
    x,r=[v.cuda() for v in data[db]]
    y,t=channel(x,'coco',db,True)
    assert len(y)==200
    if db!=1:
        assert torch.equal(t.cpu(),load(T/f'cache/A-coco-{db}.pt')['truth'])
    vals=torch.cat([sweep(p,u,v,db,[2,3,0,1])[1] for u,v in zip(y.split(16),r.split(16))]).cpu().numpy()
    tr=train[db][1].double()
    assert tr.shape==(3500,1) and tr.min()>0
    out[db]=dict(q95=float(np.quantile(vals,.95)),loss=vals.tolist(),train_min=tr.min().item(),
        train_max=tr.max().item(),train_mean=tr.mean().item(),train_sha256=digest(tr),phase_sha256=digest(t))
    print(db,out[db]['q95'],peak())
put(out,'lock.json')
