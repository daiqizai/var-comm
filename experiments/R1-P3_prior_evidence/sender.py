"""Paired sender evaluation. Receiver always sees just its selected Y and context."""
import numpy as np
from statistics_p3 import weights,ci,interval

POLICIES=['Naive-Max-Surprise','Always-Neutral','Temp-Calibrated-Sender',
          'Alpha-Beta-Aware-Sender','Explicit-1Bit-Bypass']

def utility(margin,loss):
    if loss=='accuracy': return .5+.5*np.sign(margin)
    return -np.logaddexp(0.,-margin)

def allocate(df,models):
    # Each row represents A. Use the adjacent, distinct domain for B.
    # Integrate out B's independent fair fact exactly for every A.
    n=len(df)//30
    idx=np.arange(n)^1
    aa=df.a.values.reshape(n,2,3,5)[:,0,0]
    cut=np.quantile(abs(aa[:60][:,[0,1,3,4]]),[.25,.5,.75])
    a=df.a.values
    sign=2*df.fact.values-1
    k=df.k.values
    selected=(sign*a<0)|(df.m.values==2)
    df['partner']=df.seed.values.reshape(n,30)[idx,0].repeat(30)
    df['sender_trial']=selected.astype(int)
    df['s']=abs(a)
    df['s_bin']=np.where(a==0,0,1+np.searchsorted(cut,abs(a)))
    tx=df.receiver.values
    no=df.no_send.values
    # Pair a sent or untransmitted B with the corresponding A.
    def neutral(u):
        return u.reshape(n,2,3,5)[idx,:,:,2]
    train_t=df.t.values.reshape(n,2,3,5)[:60,:,:,2]
    for rule in ['accuracy','logloss']:
        def neutral_mean(u):
            val=utility(neutral(u)*np.array([-1,1])[None,:,None],rule).mean(1)
            return np.broadcast_to(val[:,None,:,None],(n,2,3,5)).ravel()
        aa1,aa0=utility(sign*tx,rule),utility(sign*no,rule)
        b1,b0=neutral_mean(tx),neutral_mean(no)
        give_a=(aa1+b0)/2
        give_b=(aa0+b1)/2
        # Expected incremental utility, using only the fit distribution of neutral evidence.
        def policy(co):
            b,al,be=co[0],co[1],co[-1]
            inc_b=[]
            inc_a=np.zeros(len(df))
            for level in range(3):
                gains=[]
                for f in [0,1]:
                    r=2*f-1
                    e=be*train_t[:,f,level]
                    gains.append(utility(r*(b+e),rule).mean()-utility(r*b,rule))
                    mask=(k==level)&(sign==r)
                    base=b+al*a[mask]
                    inc_a[mask]=utility(r*(base[:,None]+e),rule).mean(1)-utility(r*base,rule)
                inc_b.append(np.mean(gains))
            return (inc_a>=np.array(inc_b)[k]-1e-14).astype(int)
        choices=[np.ones(len(df),int),np.zeros(len(df),int),policy(models['Global-Temp-Scaling']),
                 policy(models['Separate-Alpha-Beta']),np.ones(len(df),int)]
        polarity=1 if rule=='accuracy' else -1
        for i,p in enumerate(POLICIES):
            df[rule+'_send_A_'+p]=np.where(selected,choices[i],-1)
            value=np.where(choices[i],give_a,give_b) if i!=4 else ((rule=='accuracy')+b0)/2
            df[rule+'_'+p]=np.where(selected,polarity*value,np.nan)
            if rule=='logloss':
                fixed=df['accuracy_send_A_'+p].to_numpy()
                utility_fixed=np.where(fixed==1,give_a,give_b) if i!=4 else b0/2
                df['logloss_fixed_'+p]=np.where(selected,-utility_fixed,np.nan)
    return cut.tolist()

def sender_metrics(df):
    test=df.iloc[1800:]
    n=len(test)//30
    # Bootstrap complete, independent two-template blocks. Use identical block
    # weights in every policy comparison. Cells can contain unequal counts.
    w=weights(n//2)
    valid=test.sender_trial.to_numpy()==1
    k=test.k.values
    band=test.s_bin.values
    s=test.s.values
    def cell(sub):
        take=valid&sub
        out={'n':int(take.sum()),'mean_s':s[take].mean()}
        count=take.reshape(-1,60).sum(1)
        denom=w@count
        good=denom>0
        out['nonempty_resamples']=int(good.sum())
        def estimate(v):
            total=np.where(take,v,0).reshape(-1,60).sum(1)
            return total.sum()/count.sum(),(w[good]@total)/denom[good]
        for rule in ['accuracy','logloss','logloss_fixed']:
            choice='accuracy' if rule=='logloss_fixed' else rule
            vals=[estimate(test[rule+'_'+p].values) for p in POLICIES]
            row={p:dict(value=v,ci95=ci(reps),fraction_A=test[choice+'_send_A_'+p].values[take].mean())
                 for p,(v,reps) in zip(POLICIES,vals)}
            for i,j,name in [(3,0,'aware_vs_naive'),(3,2,'aware_vs_temp'),(0,1,'A_vs_B')]:
                direction=1 if rule=='accuracy' else -1
                gap=direction*(vals[i][0]-vals[j][0])
                delta=direction*(vals[i][1]-vals[j][1])
                row[name]=dict(improvement=gap,ci95=ci(delta),relative=gap/vals[j][0],
                               relative_ci95=ci(delta/vals[j][1]))
            out[rule]=row
        return out
    pooled=cell(k>=0)
    profiles=[]
    for i in range(3):
        cells=[cell((k==i)&(band==j)) for j in range(5)]
        profile=dict(k=i,pooled=cell(k==i),by_s=cells)
        for key in ['A_vs_B','aware_vs_naive','aware_vs_temp']:
            x=np.array([c['accuracy'][key]['improvement'] for c in cells])
            y=np.array([c['logloss'][key]['improvement'] for c in cells])
            peak=int(np.argmax(x))
            profile[key]=dict(accuracy_peak_bin=peak,
                 interior_peak=bool(x.max()>max(x[0],x[-1])+1e-12),
                 inverted_U=bool(0<peak<4 and x.max()>max(x[0],x[-1])+1e-12 and
                                 np.all(np.diff(x[:peak+1])>=-1e-12) and np.all(np.diff(x[peak:])<=1e-12)),
                 logloss_monotone=bool(np.all(np.diff(y)>=-1e-12) or np.all(np.diff(y)<=1e-12)),
                 logloss_interior_peak=bool(y.max()>max(y[0],y[-1])+1e-12))
        profiles.append(profile)
    # Descriptive shape uncertainty. Use the same dyad draw for all 15 cells.
    def boot_values(rule):
        direction=1 if rule=='accuracy' else -1
        diff=direction*(test[rule+'_'+POLICIES[0]]-test[rule+'_'+POLICIES[1]]).values
        draws=[]
        for i in range(3):
            for j in range(5):
                take=valid&(k==i)&(band==j)
                num=w@np.where(take,diff,0.).reshape(-1,60).sum(1)
                den=w@take.reshape(-1,60).sum(1)
                draws.append(np.divide(num,den,out=np.full_like(num,np.nan),where=den>0))
        return np.stack(draws,1).reshape(len(w),3,5)
    acc=boot_values('accuracy')
    logs=boot_values('logloss')
    good=np.isfinite(acc).all((1,2))
    peaks=np.argmax(np.round(acc[good],12),2)
    for i,profile in enumerate(profiles):
        a=acc[good,i]
        l=logs[good,i]
        diffs=np.diff(l,axis=1)
        profile['A_vs_B'].update(
            complete_bootstraps=int(good.sum()),
            peak_bin_ci95=ci(peaks[:,i]),
            interior_boot_fraction=float((a[:,1:4].max(1)>np.maximum(a[:,0],a[:,4])+1e-12).mean()),
            monotone_logloss_boot_fraction=float(((diffs>=-1e-12).all(1)|(diffs<=1e-12).all(1)).mean()))
    def moves(key):
        p=[r[key]['accuracy_peak_bin'] for r in profiles]
        return bool(all(r[key]['inverted_U'] for r in profiles) and p[0]<=p[1]<=p[2] and p[2]>p[0])
    gains=all(pooled['accuracy'][key]['relative']>=.05 for key in ['aware_vs_naive','aware_vs_temp'])
    peak=moves('A_vs_B')
    return dict(pooled=pooled,profiles=profiles,
                gates=dict(accuracy_5_both=bool(gains),moving_inverted_U=peak,
                           aware_vs_naive_moving_U=moves('aware_vs_naive'),
                           aware_vs_temp_moving_U=moves('aware_vs_temp'),
                           logloss_monotone_all=all(p['A_vs_B']['logloss_monotone'] for p in profiles),
                           joint=bool(gains and peak)))
