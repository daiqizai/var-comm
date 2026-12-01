"""Keep returned addresses and all on-air signal processing in physical time order."""
import csv
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
BASE = Path('/mnt/pfs/pfs-yc2F4O/modelTeam')
PARENT = BASE/'code/liulu/analysis/var_comm_causal_retransmit_20261201'
sys.path.insert(0, str(PARENT))
import run_causal as prior

OUT = ROOT/'result'
TMP = BASE/'liberai-tmp/liulu/liulu-var-comm/causal_bottleneck_shuffle_v2_20261201'


def permute(x, order):
    return x.reshape(*x.shape[:-2], 12288).index_select(-1, order).reshape_as(x)


class DeinterleavedDecoder:
    def __init__(self, model, inverse):
        self.model = model
        self.inverse = inverse

    def decode_blind_rx(self, iq):
        return self.model.decode_blind_rx(iq.index_select(1, self.inverse).contiguous())


@torch.inference_mode()
def main():
    for name, digest in json.loads((BASE/'liberai-tmp/liulu/liulu-var-comm/causal_retransmit_20261201/job/registration.json').read_text())['hashes'].items():
        assert prior.s.digest(PARENT/name) == digest
    assert prior.s.digest(PARENT/'result/events.csv') == '80dd215fd5634104a035aa0ea77ac601c65e08cdb372b3a2fcd1d077873d6911'
    prior.OUT, prior.TMP = OUT, TMP
    model, head, reg, mu, var = prior.source_setup()
    t = torch.arange(32, device='cuda')[:,None]
    c = torch.arange(384, device='cuda')[None,:]
    order = (((t+c//12)%32)*384+c).flatten()
    inverse = torch.argsort(order)
    assert torch.equal(torch.sort(order).values, torch.arange(12288,device='cuda'))
    assert torch.equal(permute(permute(mu,order),inverse),mu)
    for block in (order.reshape(32,384)//384):
        assert (torch.bincount(block,minlength=32) == 12).all()
    decoder = DeinterleavedDecoder(model,inverse)
    p_mu, p_var = permute(mu,order), permute(var,order)
    val, _ = prior.s.source('val256', OUT)
    orig_val_tx = prior.old.encode(model,val[:64])
    assert torch.equal(prior.old.decode(model,orig_val_tx[:8]), prior.old.decode(decoder,permute(orig_val_tx[:8],order)))
    plans = prior.choose(decoder,head,reg,p_mu,p_var,val[:64],permute(orig_val_tx,order))
    images, ids = prior.s.source('common500', OUT)
    assert json.loads((PARENT/'result/common500.json').read_text()) == json.loads((OUT/'common500.json').read_text())
    cache = permute(prior.old.encode(model,images),order)
    meter = prior.s.scorer()
    rows, examples = [], []
    for snr in (4,10):
        sigma = 10**(-snr/20)
        for repeat in range(4):
            for start in range(0,500,8):
                tx = cache[start:start+8]
                x = images[start:start+8].cuda().float()/255
                obs = prior.air.draws(len(tx),4212000+snr*10000+repeat*1000+start,'cuda')
                raw,z,floor = prior.common_setup(tx,obs,model,head,p_mu,p_var,sigma)
                for arm in ('first_only','fixed','adaptive'):
                    if arm == 'first_only':
                        repaired = z
                        energy = tx.abs().square().sum((1,2))
                    else:
                        kind,rule,blend = plans[snr][arm]
                        repaired,_,energy = prior.simulate(kind,rule,blend,tx,raw,z,floor,p_mu,p_var,obs,sigma,reg)
                    rec = prior.old.decode(decoder,repaired)
                    ps,ds = prior.s.quality(x,rec,meter)
                    for j, (p,d,e) in enumerate(zip(ps.tolist(),ds.tolist(),energy.tolist())):
                        row = dict(source_id=ids[start+j],snr_db=snr,repeat=repeat,arm=arm,psnr=p,dists=d,total_energy=e)
                        rows.append(row)
                        if repeat==0 and start==0 and j<3:
                            name=f'examples/{snr}_{j}_{arm}.png'
                            Image.fromarray(prior.image_rgb(rec[j:j+1])[0]).save(OUT/name)
                            examples.append(dict(**row,path=name))
            print('scored',snr,repeat,len(rows),flush=True)
    prior.s.rows(OUT/'events.csv',rows)
    prior.s.rows(OUT/'examples.csv',examples)
    prior.s.finish(OUT,events=len(rows),source_images=500,permutation_round_trip_exact=True,
                   clean_decoder_round_trip_images=8,previous_events_sha=prior.s.digest(PARENT/'result/events.csv'),
                   protocol_sha=prior.s.digest(ROOT/'protocol.json'),parent_commit='b486e89666bdb42a829767a44a795557c0c90b4f')


if __name__ == '__main__':
    main()
