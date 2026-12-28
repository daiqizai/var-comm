import guard
import numpy as np
import pandas as pd

D,K = np.indices((32,8))
T = (D-K)*np.pi/4
H = np.stack([np.cos(T), np.sin(T)],2)


def main_effect(y):
    return y.mean(0,keepdims=True)+y.mean(1,keepdims=True)-y.mean()


def r2(y,p):
    return float(1-((y-p)**2).mean()/max(1.e-30,y.var()))


def fit(train,test,name):
    def cells(df,n):
        return df[n].values.reshape(32,8)
    y,z = cells(train,name),cells(test,name)
    base = main_effect(y)
    c,s = coef = 2*((y-base)[:,:,None]*H).mean((0,1))
    pred = H@coef
    amp = np.linalg.norm(coef)
    delta = (z.argmin(1)-np.arange(32)+4)%8-4
    stats = dict(c=c,s=s,amp=amp,mean=z.mean(),modulation=2*amp/y.mean(),
                 tracks=int((abs(delta)<=1).sum()),r2=r2(z-base,pred),
                 centered_r2=r2(z-main_effect(z),pred))
    for cols in [('lin',),('cov',),('lin','cov')]:
        def features(df):
            return np.stack([(cells(df,n)-main_effect(cells(df,n))).flatten() for n in cols],1)
        beta = np.linalg.lstsq(features(train),(y-base).ravel(),rcond=None)[0]
        p = (features(test)@beta).reshape(32,8)
        stats['_'.join(cols)] = r2(z-base,p)
        stats['centered_'+'_'.join(cols)] = r2(z-main_effect(z),p)
    return stats


def summarize():
    df = pd.read_csv(guard.OUT/'stage_a_per_image.csv')
    assert len(df)==(128*4+64)*256 and np.isfinite(df.drop(columns='codec')).all().all()
    assert not df.duplicated(['image','a','codec','d','k']).any()
    df['split'] = np.where(df.image<64,'fit','test')
    table = df.groupby(['codec','a','split','d','k']).mean(numeric_only=True).drop(columns='image')
    table.to_csv(guard.OUT/'stage_a_dk_table.csv')
    out = {}
    for (codec,a),sub in df.groupby(['codec','a']):
        g = table.loc[codec,a]
        train = g.loc['fit']
        test = g.loc['test'] if 'test' in g.index.get_level_values(0) else train
        key = codec+str(a)
        out[key] = {n:fit(train,test,n) for n in ['zncc','raft']}
        out[key]['n'] = sub.image.nunique()
        out[key]['mono_k'] = sub.groupby('k')[['mse_l','lpips_l','mse_r','lpips_r']].mean().to_dict('list')
    for name in ('zncc','raft'):
        for key in ('identity0','aa0','decimate0'):
            out[key][name]['ratio'] = out[key][name]['amp']/out['VAE0'][name]['amp']
    guard.dump('stage_a_summary.json',out)


if __name__=='__main__':
    summarize()
