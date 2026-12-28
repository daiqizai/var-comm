import guard
import csv
import numpy as np
from guard import OUT, save
from representation import data, features
from coding import P, allocations, classical, losses

SCOPES = ['locomotion','all6','raw_locomotion','raw_all6']


def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def fold_run(x,ids,folds,k,scope,rows):
    train = folds!=k
    test = sorted(set(ids[~train].tolist()))
    people = sorted(set(ids[train].tolist()))
    assert len(people)==18 and len(test)==3 and not set(people)&set(test)
    w = train.astype(float)/np.bincount(ids)[ids]/18
    Y,X,ko,A,R,info = features(x,w,scope.startswith('raw'))
    base = np.sum(Y**2,axis=1)
    info.update(scope=scope,fold=k,train=people,test=test,train_L0=float(w@base))
    cases,priv,fixed,adaptive,order = allocations(Y,X,ko,w,A)
    info.update(fixed_bits_O=fixed,adaptive_bits_O=adaptive.tolist(),
                order=order.tolist(), classical=[])
    rotated = [losses(Y,w,R,x) for x in [(X[:,0]>=0)*1.,(X[:,ko-1]>=0)*1.,X[:,0]]]
    groups = {i:ids==i for i in test}

    def add(method,sensor,state,share,remote=32):
        for i,mask in groups.items():
            m,h = state[mask].mean(0)
            rows.append(dict(scope=scope,fold=k,participant=i,n=int(mask.sum()),kO=ko,
                             sensor=sensor,method=method,p=p,L0=base[mask].mean(),
                             missed=m,arrived=h,D=(1-p)*m+p*h,older_share=share,
                             remote=remote,local=192,remote_header=16,local_header=16,
                             total=256 if remote==32 else 'privileged'))

    for j,(state,mass,detail) in enumerate(classical(Y,X,A,w)):
        p = P[j]
        info['classical'].append(dict(p=p,**detail))
        for sensor,loss in [('AF',[cases[0],cases[32],priv]),('AO',rotated)]:
            add('Remote-Fresh-Only',sensor,loss[0],0)
            add('Remote-Old-Only',sensor,loss[1],1)
            add('Privileged-Uncompressed-Fresh',sensor,loss[2],0,'exact')
        add('Best-Fixed-Allocation','AF',cases[fixed],fixed/32)
        add('Adaptive-Lag-Coder','AF',cases[adaptive[j]],adaptive[j]/32)
        add('Classical-CondGauss-RemoteRD','AF',state,1-mass[0])
    return info


def run():
    x,ids,act,folds = data()
    rows,design = [],[]
    for scope in SCOPES:
        use = act<= (6 if scope.endswith('all6') else 3)
        for k in range(7):
            print(scope,k,flush=True)
            design.append(fold_run(x[use],ids[use],folds[use],k,scope,rows))
    write_csv('stage_c_per_participant.csv',rows)
    save('stage_c_fits.json',design)


if __name__ == '__main__':
    run()
    from inference import analyze
    analyze()
    guard.done = True
