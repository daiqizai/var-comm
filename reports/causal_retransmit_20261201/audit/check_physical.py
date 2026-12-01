"""Exercise the actual causal PHY on CPU with constructed feedback/echo errors."""
import hashlib
import json
from pathlib import Path
import sys

import torch


def check(phy, source_sha):
    torch.set_num_threads(1)
    torch.manual_seed(20261201)
    device = 'cpu'
    n = 3
    def cn(*sizes):
        return torch.view_as_complex(torch.randn(*sizes, 2))/2**.5

    mu = cn(32,384)*.4
    var = torch.ones(32,384)
    tx = cn(n,32,384)+mu
    tx /= tx.abs().square().mean((1,2),keepdim=True).sqrt()
    base = cn(n,32,384)
    initial_gain = torch.arange(1,9).float()
    initial_gain[0], initial_gain[1] = 2., .1
    raw = mu.reshape(1,4,8,384).expand(n,-1,-1,-1)*initial_gain[None,None,:,None]
    words = phy.walsh(device)
    h = torch.ones(n,4,9,dtype=torch.complex64)
    floor = torch.full((n,),.25)
    rev = torch.zeros(n,4,32,dtype=torch.complex64)
    fwd = torch.zeros(n,4,480,dtype=torch.complex64)
    # Synthetic regressor deliberately inspects all entries supplied to it.
    # Thus even the local response changes when the caller accidentally appends
    # unseen measurements to the input within a group.
    def reg(x):
        return torch.roll(x[...,:1],1,1)+x[...,-1:]*x[...,1:2]
    def run(rule='gain', received=raw, transmitted=tx, z=base, noise_floor=floor,
            hidden=h, forward=fwd, reverse=rev,kind='adaptive'):
        return phy.protect(kind,rule,received,transmitted,z,mu,var,noise_floor,
                           hidden,forward,reverse,1.,reg,1.)

    for word in range(8):
        for phase in (.0,.65,2.58):
            decoded = phy.receive_id(torch.tensor([word]),words,
                                     torch.polar(torch.tensor([.3]),torch.tensor([phase])),rev[:1,0])
            assert decoded.item()==word

    n_future=0
    for rule in ('gain','residual','learned'):
        _,original,_=run(rule)
        for r in range(3):
            corrupted=raw.clone()
            corrupted[:,r+1:]=cn(*corrupted[:,r+1:].shape)*21
            alt_h=cn(n,4,9)
            # Alter even final-decoder-only estimates and unavailable TX/noise.
            _,alternative,_=run(rule,received=corrupted,transmitted=-tx,
                                z=-base,noise_floor=floor*2,hidden=alt_h,
                                forward=cn(n,4,480),reverse=cn(n,4,32))
            assert torch.equal(original[:,:r+1,0],alternative[:,:r+1,0])
            n_future+=n*(r+1)

    correct,zledger,ae=run()
    assert (zledger[:,:,:3]==1).all() and (zledger[:,:,3]==1).all()
    wrong_reverse = (words[4]-words[1])[None,None,:].expand(n,4,-1).clone()
    discarded,dledger,_=run(reverse=wrong_reverse)
    assert (dledger[:,:,0]==1).all() and (dledger[:,:,1:3]==4).all() and (dledger[:,:,3]==0).all()
    assert torch.equal(discarded,base)
    # Actual TX slot 4, RX believes it requested and received slot 1. An oracle
    # check would silently discard this; an oracle address would update slot 4.
    wrong_echo=fwd.clone();wrong_echo[:,:,64:96]=words[1]-words[4]
    falsely_accepted,mledger,_=run(reverse=wrong_reverse,forward=wrong_echo)
    assert (mledger[:,:,0]==1).all() and (mledger[:,:,1]==4).all() and (mledger[:,:,2:4]==1).all()
    changed=(falsely_accepted-base).reshape(n,4,8,384).abs().amax(-1)>0
    expected=torch.zeros_like(changed);expected[:,:,1]=True
    assert torch.equal(changed,expected)
    fixed_min, fixed_max=1e6,0.
    for rule in ['spread']+[f'slot{i}' for i in range(8)]:
        _,_,fe=run(rule,kind='fixed')
        assert torch.max(torch.abs(fe-ae))<.02
        fixed_min=min(fixed_min,float(fe.min()));fixed_max=max(fixed_max,float(fe.max()))
        for r in range(4):
            assert len(torch.unique(phy.fixed_coords(rule,r,device)))==480
    return dict(implementation_sha256=source_sha,platform='CPU torch '+torch.__version__,
                fixture='Constructed unit-power payload frames, no model or GPU; conformance only.',
                future_hidden_perturbation_request_comparisons=n_future,
                gain_residual_and_learned_prefix_invariance=True,
                orthogonal_address_noncoherent_correct_noise_free_cases=24,
                forced_reverse_error_echo_detected_and_discarded=n*4,
                forced_double_address_error_accepted_at_requested_slot=n*4,
                fixed_address_masks_checked=9*4,
                actual_adaptive_energy_range=[float(ae.min()),float(ae.max())],
                actual_fixed_energy_range=[fixed_min,fixed_max],aggregate_target_energy=14080)


if __name__=='__main__':
    target=Path(__file__).resolve().parent.parent/'physical.py'
    sys.path.insert(0,str(target.parent))
    import physical
    print(json.dumps(check(physical,hashlib.sha256(target.read_bytes()).hexdigest()),indent=2))
