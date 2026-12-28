"""Learn alternative default actions for each code using development inputs only."""
import sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'select76'))
from sources import TASKS,inputs,features,predict,model,Book,rank,fit_cost,LIMIT,write,archive,CODES
METHODS=['legacy','all_D','miss_D','miss_log']
def dev_masks(x,p,seq):
    z=[rank(x,fit_cost(x))>=LIMIT,rank(x,fit_cost(x,'temporal'))>=LIMIT]
    for j in ['marginal','xor','context']:
        z.append(Book(model(x,p,j,True)).rank(x)>=LIMIT)
    z.append(z[-1] if len(np.unique(p))>1 else Book(model(x,seq,'context',True)).rank(x)>=LIMIT)
    return np.array(z).T
def learned(g):
    x=g['x'];te=g['te'];tr=~te;q=g['q'];a,b=features(x)
    # The teacher's development actions are known to both sides during design.
    train_labels=np.where(tr,g['y'],-1)
    teacher=predict(np.c_[a,b],train_labels,tr&(train_labels>=0),tr,q)
    y=teacher.argmax(1);d=np.full(len(x),-1);d[tr]=y
    all_pred=predict(a,d,tr,te,q).argmax(1)
    masks=dev_masks(x[tr],g['p'][tr],g['seq'][tr])
    pred=[];cache={}
    for j in range(6):
        flag=masks[:,j];train=np.zeros(len(x),bool);train[tr]=flag
        key=np.packbits(flag).tobytes()
        if key not in cache:
            labels=np.unique(y[flag])
            if len(labels)<2:
                lr=np.full(te.sum(),labels[0]) if len(labels) else all_pred
                reg=lr
            else:
                lr=predict(a,d,train,te,q).argmax(1)
                scale=StandardScaler().fit(a[train])
                fitted=Ridge(alpha=100.,solver='cholesky').fit(scale.transform(a[train]),np.log(teacher[flag]))
                reg=fitted.predict(scale.transform(a[te])).argmax(1)
            cache[key]=np.column_stack([all_pred,lr,reg]).astype('u1')
        pred.append(cache[key])
    return np.stack(pred,axis=1),masks.sum(0),len(cache)
def main(src):
    out=[];audit=[]
    for g in inputs(src):
        j,s=g['fold'],g['seed'];idx=g['te']
        assert not np.intersect1d(g['p'][idx],g['p'][~idx]).size
        v,n,k=learned(g)
        out.append(v)
        audit.append(dict(source=src,fold=j,seed=s,dev=int((~g['te']).sum()),test=int(idx.sum()),unique_masks=k,
                          **dict(zip(CODES,n)),people_overlap=0))
        print('trained',src,j,s,flush=True)
    pred=np.concatenate(out)
    assert pred.shape==(sum(row['test'] for row in audit),6,3)
    np.savez_compressed(P/'cache'/f'{src}.npz',pred=pred)
    write(P/'cache'/f'{src}_train.csv',audit)
if __name__=='__main__':
    for s in sys.argv[1:] or TASKS:main(s)
