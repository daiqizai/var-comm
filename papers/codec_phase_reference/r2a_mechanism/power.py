from core import *
def ustat(x):
    z=x.flatten(1).double()
    n=len(x)
    total=float(z.square().sum())
    num=float(z.sum(0).square().sum())
    return dict(n=n,U_percent=100*(num-total)/((n-1)*total),naive_percent=100*num/(n*total),
                energy_mean=total/n,max_energy_error=float((z.square().sum(1)-4096).abs().max()))
def run():
    train=load(SWIN_DATA/'train.pt')
    out={}
    for db in DB:
        mu,cbar=fit_mu(train,db)
        tr=train[db][0].cuda()
        row=dict(cbar=float(cbar))
        def stats(x):
            z=x-mu
            c=norm(z)
            return dict(intact=ustat(x),zm=ustat(z*c),c_std=float(c.std()),c_mean=float(c.mean()))
        row['train']=stats(tr)
        xs=[]
        for name in SIZES:
            x=load(SWIN_DATA/f'{name}.pt')[db][0].cuda()
            xs.append(x)
            row[name]=stats(x)
        row['all_test']=stats(t.cat(xs))
        out[db]=row
        for k,v in row.items():
            if isinstance(v,dict): print(db,k,v['intact']['U_percent'],v['zm']['U_percent'],v['zm']['naive_percent'])
    dumps(LOCAL/'power.json',out)
if __name__=='__main__':run()
