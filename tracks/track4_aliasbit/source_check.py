"""No channel comparison here. Measure native input scaling and single-grid quantization loss."""
from summarize import *

@torch.no_grad()
def main():
    setup()
    v=vae().half()
    ev=ImageEvaluator()
    E=load('E.pt').cuda()
    x,k,rgb=[torch.cat(t).cuda() for t in zip(*(load(name+'.pt') for name in SETS))]
    rgb=rgb.float()/255
    ref=ev.dino_features(rgb,16)
    out={}
    for name,z in [('f',x),('single_lookup',E[k])]:
        rec=torch.cat([v.fhat_to_img(q.permute(0,3,1,2)).float() for q in z.half().split(11)])*.5+.5
        vals=ev.evaluate(rgb,rec,ref,16)
        vals['rms']=z.square().mean((1,2,3)).sqrt().cpu().numpy()
        assert all(np.isfinite(a).all() for a in vals.values())
        out[name]={ds:{m:float(a[sl].mean()) for m,a in vals.items()} for ds,sl in [*slices(),('pooled',slice(None))]}
        print(name,out[name]['pooled'],mb())
    atomic_json_dump(out,'source_check.json')
if __name__=='__main__':main()
