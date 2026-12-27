"""Check receiver precision and gradient paths on a small held-out batch."""
import torch
import torch.nn.functional as F
from tier12_common import (swinjscc_decode, swinjscc_encode,
                           load_official_swinjscc, atomic_json_dump)
from protocol import setup, load, SWIN_DATA, CACHE, inputs, agc, equalize, unpack, peak
from optimize import Projection

def main():
    setup()
    torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    fp32,ids = load_official_swinjscc()
    half = Projection()
    data = load(SWIN_DATA/'kodak.pt')
    r,rms,_,_ = inputs('kodak',4,data,True)
    r,rms = r[:4],rms[:4]
    theta = torch.zeros((4,4),device='cuda',requires_grad=True)
    lg = agc(r,4).log().requires_grad_(True)
    y = unpack(equalize(r,theta,lg.exp()))
    # Unwrap only the no_grad decorators for an independent reference gradient.
    rec = swinjscc_decode.__wrapped__(fp32,ids,y,rms,256,4,4)
    target = swinjscc_encode.__wrapped__(fp32,ids,rec,32,4,4)[0]
    exact = (target-y).square().mean((1,2,3))
    ref = torch.autograd.grad(exact.sum(),(theta,lg))
    approx = half.loss(r,rms,4,theta,lg)
    grad = torch.autograd.grad(128*approx.sum(),(theta,lg))
    cos = [F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item() for a,b in zip(ref,grad)]
    delta = (exact-approx).abs().max().item()
    assert delta<.005 and min(cos)>.90
    assert all(p.grad is None and not p.requires_grad for net in (fp32,half.net) for p in net.parameters())
    check = dict(max_abs_loss_error=delta,phase_gradient_cos=cos[0],log_gain_gradient_cos=cos[1],
                 peak_GiB=peak(),sample='first four Kodak24, 5B at 4 dB, AGC and zero phase')
    print(check)
    atomic_json_dump(check,CACHE/'precision.json')
if __name__=='__main__':
    main()
