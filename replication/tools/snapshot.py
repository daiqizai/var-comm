"""Build readable extracts and consistency checks from archived CSV output."""
import csv,sys
from pathlib import Path
def get(path):return list(csv.DictReader(path.open()))
sources=['MHEALTH','PAMAP2','DSADS']
def extract(base):
    out=[]
    for src,d in zip(sources,['chest84','pam85','dsads98']):
        data={'source':src}
        def table(folder,item):return get(base/folder/'tables'/(src+'_'+item+'.csv'))
        def add(row,cols,prefix=''):
            for key in cols.split():data[prefix+key]=float(row[key])
        early=table('cut90','summary')
        st={r['stage']:r for r in early}
        for k in ['first','second','third','final','early_only','late_only','both']:
            add(st[k],'z match miss truth',k+'_')
        add(st['first'],'n people opportunity switch_miss pair_miss match_lo match_hi truth_lo truth_hi pair_gap pair_gap_lo pair_gap_hi label')
        add(st['final'],'scored ridge_rel ridge_lo ridge_hi')
        a=get(base/d/'tables/audit.csv')
        for k in 'candidates archives with_target'.split():data[k]=sum(int(x[k]) for x in a)
        assert sum(int(x['n']) for x in a)==data['n'] and all(int(x['errors'])==0 for x in a)
        agree=[x for x in table('cut90','people') if x['stage']=='first']
        data['up']=sum(float(t['match'])>0 for t in agree)
        add(table('rows87','summary')[0],'keys repeated mixed empirical_floor conflicts observed_floor')
        for policy in ['old_1','old_2','old_3','old_4','old_8','ridge_1','ridge_2','ridge_3','ridge_4','ridge_8','check_1','check_16']:
            row=next(x for x in table('extra99','controls') if x['method']==policy and x['stage']=='first')
            add(row,'gap lo hi records mismatch truth',policy+'_')
        assert data['old_8_gap']==0
        for k in ['ridge','trees']:
            target=next(x for x in table('proxy95','summary') if x['mode']=='local' and x['reader']==k)
            add(target,'control extra rel lo hi up net','proxy_'+k+'_')
        opts=table('quota91','options')
        assert len(opts)==43
        add(opts[0],'miss correct','only_')
        add(table('quota91','summary')[0],'gap lo hi','vol_')
        add(table('extra99','cache')[0],'checked flag_zero any_damaged old_damaged z_damaged','cache_')
        add(table('extra99','host')[-1],'median_us p95_us','host_')
        for g in table('discrete102','summary'):add(g,'quota max_delivery gap switch joint observed min_count','compact_'+g['case']+'_')
        assert all(float(g['joint_benefit'])==0 for g in table('discrete102','policies'))
        for g in table('discrete102','price_summary'):add(g,'score_gap score_lo score_hi correct_gap records_gap','compact_'+g['aim']+'_')
        assert abs(data['first_z']-data['early_only_z']-data['both_z'])<1e-6
        assert abs(data['final_z']-data['late_only_z']-data['both_z'])<1e-6
        out.append(data)
    return out
if __name__=='__main__':
    r=extract(Path(sys.argv[1]))
    with open(sys.argv[2],'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=['metric']+sources);wr.writeheader()
        for k in r[0]:
            if k!='source':wr.writerow(dict(metric=k,**dict(zip(sources,[v[k] for v in r]))))
