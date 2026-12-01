"""Causal schedules for block-selective repetition with a reciprocal noisy control link."""
import math

import torch


L = 384
M = 8
ROUNDS = 4
AIR = 480
REPAIR_ENERGY = 448


def draws(n, seed, device):
    rng = torch.Generator(device=device).manual_seed(seed)

    def cn(shape):
        return torch.view_as_complex(torch.randn(*shape, 2, generator=rng, device=device)) / math.sqrt(2)

    # Constant fading within each physical block. Correlation between block centers
    # accounts for the repair block's 480-symbol duration, including the guard times.
    lengths = ([L]*8+[AIR])*4
    innovation = cn((n,len(lengths)))
    h = innovation.clone()
    for i in range(1,len(lengths)):
        rho = .85**((lengths[i-1]+lengths[i])/(2*L))
        h[:,i] = rho*h[:,i-1] + math.sqrt(1-rho*rho)*innovation[:,i]
    fading = h.reshape(n,4,9)
    base_noise = cn((n,4,8,L))
    # Use the noise sample at the corresponding physical time for both arms.
    forward_noise = cn((n,4,AIR))
    reverse_noise = cn((n,4,32))
    return fading, base_noise, forward_noise, reverse_noise


def template_gain(observed, template):
    return (observed*template.conj()).mean(-1) / template.abs().square().mean(-1).clamp_min(1e-6)


def request(rule, received, template, variance, state_reg):
    """Exactly one round's eight received first-pass blocks, no future argument."""
    assert received.shape[1:] == (8,L) and template.shape == (8,L)
    hhat = template_gain(received, template)
    if rule == "gain":
        score = hhat.abs().square()
    elif rule == "residual":
        power = (received-hhat[...,None]*template).abs().square().mean(-1)
        score = hhat.abs().square()*variance.mean(-1) / power.clamp_min(1e-7)
    elif rule == "learned":
        part = received.reshape(len(received),8,8,48)
        prior = template.reshape(8,8,48)
        cross = (part*prior.conj()).mean(-1)
        energies = part.abs().square().mean(-1)
        db = lambda x: 10*torch.log10(x.clamp_min(1e-10))
        scale = db(energies.mean((1,2)))[:,None,None].expand(-1,8,1)
        inp = torch.cat((db(energies).clamp(-35,35)/12,cross.real,cross.imag,
                         hhat.real[...,None],hhat.imag[...,None],scale/12),dim=-1)
        score = state_reg(inp).squeeze(-1)
    else:
        raise ValueError(rule)
    return score.argmin(-1)


def walsh(device):
    mat = torch.ones((1,1),device=device)
    for _ in range(3):
        mat = torch.cat((torch.cat((mat,mat),1),torch.cat((mat,-mat),1)),0)
    words = mat.repeat(1,4).to(torch.complex64)
    assert torch.allclose(words@words.conj().T,32*torch.eye(8,device=device,dtype=words.dtype))
    return words


def receive_id(sent, words, h, awgn):
    signal = words[sent]*h[:,None] + awgn
    return (signal @ words.conj().T).abs().argmax(1)


def fixed_coords(rule,round_id,device):
    # A rotation on each source block spreads its repeat coordinates spatially.
    def interleave(block, count):
        local = torch.div(torch.arange(count,device=device)*L,count,rounding_mode="floor")
        return block*L+(local+19*round_id+11*block)%L
    if rule == "spread":
        idx = torch.cat([interleave(k,60) for k in range(8)])
    else:
        k0 = int(rule.removeprefix("slot"))
        others = [k for k in range(8) if k != k0]
        idx = torch.cat([interleave(k0,L)]+[interleave(k,13+int(i<5)) for i,k in enumerate(others)])
    assert len(idx)==AIR and idx.unique().numel()==AIR
    return idx


def gather(x, index):
    return x.reshape(len(x),-1).gather(1,index)


def repeat_send(x, index, energy, fade, awgn):
    v = gather(x, index)
    scale = (energy / v.abs().square().sum(-1)).sqrt()
    sent = v*scale[:,None]
    measured = sent.abs().square().sum(-1)
    return sent*fade[:,None]+awgn, measured


def merge(base_z, raw, template, variance, index, repeat_y, accepted, floor, blend):
    """Use only received observations, public template and population variance."""
    n = len(raw)
    mu = gather(template.expand(n,-1,-1),index)
    var = gather(variance.expand(n,-1,-1),index).clamp_min(.015)
    h2 = template_gain(repeat_y,mu)
    n0 = floor[:,None]
    h1 = template_gain(raw,template)
    h1pow = h1.abs().square().gather(1,index//L)
    h2pow = h2.abs().square()[:,None]
    # The channel estimate absorbs the repeat TX normalization. Its private
    # per-image scale is never passed to the downstream receiver.
    repeat_z = mu + var*h2.conj()[:,None]*(repeat_y-h2[:,None]*mu)/(h2pow*var+n0)
    w = blend*h2pow/(h1pow+h2pow+n0/var)
    z = gather(base_z,index)
    value = torch.where(accepted[:,None], z+w*(repeat_z-z),z)
    return base_z.reshape(n,-1).clone().scatter_(1,index,value).reshape_as(base_z)


def round_observation(tx, fading, base_noise, sigma, template, variance):
    raw = tx.reshape(-1,4,8,L)*fading[:,:,:8,None] + sigma*base_noise
    reshaped = raw.reshape(-1,32,L)
    h = template_gain(reshaped,template)
    mean_energy = (variance+template.abs().square()).mean(-1)
    # Final decoder may use the full frame; the request is made in request()
    # above and never reads the following decoder-only noise-floor statistic.
    floor = (reshaped.abs().square().mean(-1)-h.abs().square()*mean_energy).median(1).values.clamp(.05,1.)
    return raw, floor


def protect(kind, rule, raw, tx, base_z, template, variance, floor, fading,
            forward_noise, reverse_noise, sigma, state_reg, blend):
    n=len(tx)
    num=torch.arange(n,device=tx.device)
    address=torch.arange(L,device=tx.device)
    words=walsh(tx.device)
    rounds, ledgers=[],[]
    for r in range(ROUNDS):
        block=slice(r*8,r*8+8)
        y=raw[:,r]
        mu=template[block]
        var=variance[block]
        h=fading[:,r,8]
        physnoise=forward_noise[:,r]*sigma
        if kind=="adaptive":
            req=request(rule,y,mu,var,state_reg)
            sent_id=receive_id(req,words,h,reverse_noise[:,r]*sigma)
            echo=receive_id(sent_id,words,h,physnoise[:,64:96])
            idx_tx=sent_id[:,None]*L+address
            idx_rx=req[:,None]*L+address
            accept=echo==req
            observation,power=repeat_send(tx[:,block],idx_tx,384,h,physnoise[:,96:])
            energy=power+64
        else:
            idx_rx=fixed_coords(rule,r,tx.device)[None,:].expand(n,-1)
            observation,energy=repeat_send(tx[:,block],idx_rx,448,h,physnoise)
            accept=torch.ones(n,dtype=torch.bool,device=tx.device)
            req=sent_id=echo=torch.full((n,),-1,device=tx.device)
        rounds.append(merge(base_z[:,block],y,mu,var,idx_rx,observation,accept,floor,blend))
        ledgers.append(torch.stack((req,sent_id,echo,accept.int(),energy),1))
    all_ledgers=torch.stack(ledgers,1)
    actual=tx.abs().square().sum((1,2))+all_ledgers[:,:,-1].sum(1)
    assert (actual-14080).abs().max()<.02
    return torch.cat(rounds,1), all_ledgers, actual
