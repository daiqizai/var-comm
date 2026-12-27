"""CPU-only non-central complex moments and empirical M4 sampling noise."""
import math
from pathlib import Path
import torch
from tier12_common import atomic_json_dump

def sample_m4(z):
    values=z.pow(4).mean((-1,-2,-3))
    mu=values.mean()
    sd=(values-mu).abs().square().mean().sqrt()
    err=values.angle()/4
    return dict(symbols=z[0,0].numel(),n=values.numel(),
                abs_mean_m4=mu.abs().item(),complex_sd=sd.item(),mean_over_sd=(mu.abs()/sd).item(),
                mod90_rmse_deg=math.degrees(err.square().mean().sqrt().item()),
                mod90_mae_deg=math.degrees(err.abs().mean().item()),
                resultant_length=torch.polar(torch.ones_like(err),err*4).mean().abs().item())

def main():
    torch.set_num_threads(5)
    torch.manual_seed(303)
    cache=Path(__file__).resolve().parent/'cache'/'k32'
    data=torch.load(cache/'train.pt',map_location='cpu',weights_only=True)
    stats={}
    for db in (1,4,7,10,13):
        x=data[db][0][:3000].double()
        v=x.permute(1,0,2,3).reshape(32,-1)
        u=(v-v.mean(1,keepdim=True))/v.std(1,correction=0,keepdim=True)
        z=torch.complex(v[::2],v[1::2])
        ez=z.mean(1)
        row=dict(real_mean=v.mean(1).tolist(),real_sd=v.std(1,correction=0).tolist(),
                 real_skewness=u.pow(3).mean(1).tolist(),real_excess_kurtosis=(u.pow(4).mean(1)-3).tolist(),
                 complex_power=z.abs().square().mean(1).tolist(),
                 abs_Ez2=z.square().mean(1).abs().tolist(),
                 abs_centered_pseudocovariance=(z-ez[:,None]).square().mean(1).abs().tolist(),
                 abs_Ez4=z.pow(4).mean(1).abs().tolist())
        z=z.reshape(16,3000,2,8,2,8).permute(1,2,4,0,3,5).reshape(3000,4,16,8,8)
        y=z+torch.randn_like(z)*10**(-db/20)
        row['clean']=sample_m4(z)
        row['noisy']=sample_m4(y)
        row['noisy_subtile']=sample_m4(y[...,:4,:4])
        stats[db]=row
        print(db,row['noisy'])
    atomic_json_dump(stats,cache/'moments.json')

if __name__=='__main__':
    main()
