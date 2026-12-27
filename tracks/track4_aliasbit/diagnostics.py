"""Describe graph overlap and label geometry without touching the test splits."""
from data import *
import torch.nn.functional as F

def alignment(a,b):
    return float(F.cosine_similarity(a.reshape(-1),b.reshape(-1),dim=0))
def run():
    torch.set_num_threads(3)
    E=load('E.pt').double()
    cuts=load('cuts.pt')
    idx=torch.triu_indices(len(E),len(E),offset=1)
    training=torch.cat([load(f'train{i}.pt')[1] for i in range(8)])
    counts=training.flatten().bincount(minlength=len(E)).double()
    p=counts/counts.sum()
    x=E-p@E
    total=p@x.square().sum(1)
    result={}
    for d in ['3','5']:
        a,b=['p'+d,'r'+d]
        g,h=[load('W_'+key+'.pt')[idx[0],idx[1]].double() for key in (a,b)]
        for mat in (g,h):
            assert (mat>=0).all() and mat.isfinite().all()
        n=round(.01*g.numel())
        mask=torch.zeros_like(h,dtype=torch.bool)
        mask[g.topk(n).indices]=True
        overlap=float(mask[h.topk(n).indices].double().mean())
        geom={}
        for name,bit in cuts[b].items():
            bit=bit.double()
            m=p@bit
            cov=(p*bit)@x
            geom[name]=dict(train_positive=float((m+1)/2),
                source_variance_explained_without_observation=float(cov.square().sum()/((1-m.square())*total)))
        result[d]=dict(top_edge_overlap=overlap,graph_cosine=alignment(g,h),
                       partition_absolute_cosine=abs(alignment(cuts[a]['AliasBit_MaxCut'].double(),cuts[b]['AliasBit_MaxCut'].double())),
                       alt_label_geometry=geom)
    print(result)
    atomic_json_dump(result,'diagnostics.json')
if __name__=='__main__':run()
