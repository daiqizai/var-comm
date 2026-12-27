from data import *
import hashlib
torch.set_num_threads(4)
E=load('E.pt')
seen=set()
for i,name in enumerate([f'train{j}' for j in range(8)]+['dev','coco','kodak','imagenet']):
    z,k,rgb=load(name+'.pt')
    if i<8: x=load_coco('train2017',min(512,4000-i*512),offset=i*512,uint8=True)
    elif name=='coco': x=load_coco('val2017',200,uint8=True)
    elif name=='kodak': x=(load_kodak24()*255).byte()
    else: x=(load_imagenet300('dev' if name=='dev' else 'test')*255).byte()
    assert torch.equal(x,rgb)
    assert len(rgb)>0
    assert z.shape==(len(x),16,16,32) and z.isfinite().all()
    mismatches=sum((nearest(a,E)!=b).sum().item() for a,b in zip(z.split(16),k.split(16)))
    assert mismatches==0
    hashes=[hashlib.sha256(im.numpy().tobytes()).digest() for im in x]
    print(name,len(x),'prior duplicates',sum(h in seen for h in hashes),'cpu nearest disagreements',mismatches)
    seen.update(hashes)
