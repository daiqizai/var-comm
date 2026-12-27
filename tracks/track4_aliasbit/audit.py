"""Independent sanity checks on the exported summary and paired records."""
from summarize import *
def audit():
    result=json.loads(DEST.read_text())
    assert result['status']=='complete'
    assert result['image_jobs']==result['expected_jobs']==282
    assert len(result['cases'])==54 and len(result['sweeps'])==12
    for row in result['cases']+result['sweeps']:
        B=row['B']
        means=row['means']
        assert set(means)==set(plan(B))
        for method,ms in means.items():
            assert all(np.isfinite(ms[m]) for m in MAIN)
            assert 0<=ms['Token_Top1_Acc']<=1
            assert 0<ms['psnr']<100 and ms['Embedding_MSE']>0
        for a,b in pairs(B):
            vals=row['paired'][a+' - '+b]
            for m in MAIN:
                d=vals[m]
                assert abs(d['mean']-means[a][m]+means[b][m])<1e-10
                assert d['ci95'][0]<=d['ci95'][1]
        for a in [JOINT,POST]:
            assert means[a+'_T05']['Token_Top1_Acc']==means[a+'_MAP']['Token_Top1_Acc']==means[a]['Token_Top1_Acc']
    for row in result['sweeps']:
        if row['dataset']!='pooled':continue
        print(row['B'],row['channel'])
        cases=[r for r in result['cases'] if r['B']==row['B'] and r['channel']==row['channel']]
        assert len(cases)==18
        for name,values in row['means'].items():
            for key in MAIN:
                v=sum(c['means'][name][key]*SETS[c['dataset']] for c in cases)/(374*6)
                assert abs(v-values[key])<1e-10
        for key in MAIN:
            counts=defaultdict(int)
            for c in cases:
                f=min if key in LOW else max
                counts[f(c['means'],key=lambda n:c['means'][n][key])]+=1
            print(key,dict(counts))
    print('audit passed')
if __name__=='__main__':audit()
