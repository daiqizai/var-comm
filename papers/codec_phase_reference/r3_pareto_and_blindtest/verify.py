"""Independent aggregate, matching, and waveform checks on the exported file."""
from summarize import *

def check():
    doc=json.loads(OUTPUT.read_text())
    imgs=doc['source_audit']
    assert len(set(imgs['sources']))==200 and len(imgs['diagnostics'])==374
    assert set(imgs['sources']).isdisjoint(imgs['diagnostics'])
    src=load(C/'encoded.pt')
    assert imgs['sources']==[digest(x) for x in (255*src['rgb']).round().byte()]
    raw=doc['raw']
    draws=set()
    for ex,db,k,mode in configurations():
        d=raw[key(ex,db,k,mode)]
        a=d['audit']
        if mode==E:
            y,r,t,ids,audit=waveform(src,ex,db,k)
            assert audit==a and ids==d['source'] and t.tolist()==d['truth']
            if k==0:
                for draw in a['draws']:
                    assert draw['seed'] not in draws
                    draws.add(draw['seed'])
            else:
                z,pilots,mask=split_pilots(y,k)
                assert torch.equal(z.flatten(2)[:,:,pilot_ids(k)],torch.zeros_like(pilots))
                assert int(mask.sum())==8192-8*k
                assert torch.equal(pilots,y.flatten(2)[:,:,pilot_ids(k)])
                err=(pilots.sum(2).angle().cpu()-torch.tensor(d['est'][ML])).abs().max()
                assert err<1e-6
        if ex==2:
            assert a['total_symbols']==a['data_symbols']+a['pilot_symbols']==4096
            assert max(a['max_abs_energy_error'],a['max_abs_quadrant_error'],a['max_abs_payload_error'])<1e-5
        if mode in (Q6,Q8):
            assert all(len(np.unique(r))<=2**BITS[mode] for r in d['rms'].values())
        elif mode==FIX:
            assert all(len(np.unique(r))==1 for r in d['rms'].values())
        elif mode==E:
            assert all(r==d['rms_ref'] for r in d['rms'].values())
        elif mode==CAL:
            assert d['est']==raw[key(ex,db,k,FIX)]['est']
        if k==2:
            assert d['est'][ML]==raw[key(2,db,k,E)]['est'][ML]
        if 'starts' in d:
            assert np.isclose(np.percentile(doc['diagnostic'][str(db)]['loss'],95),
                              doc['diagnostic'][str(db)]['q95'])
            if ex==1:
                ok=np.array(d['alarm_loss'])<=doc['diagnostic'][str(db)]['q95']
                assert np.array_equal(np.array(d['est'][A])[ok],np.array(d['est'][B])[ok])
    assert len(draws)==27
    for label,ex,dbs,n,nmethods in [('C1',1,DB,3000,8),('stress',1,[1],300,8),('C2',2,DB,900,33)]:
        assert len(doc[label]['rows'])==nmethods
        for name,row in doc[label]['rows'].items():
            m=row['method']
            ds=[raw[key(ex,db,row['K'],row['mode'])] for db in dbs]
            e=np.concatenate([np.array(d['est'][m])-np.array(d['truth']) for d in ds])
            u=np.abs(np.arctan2(np.sin(e),np.cos(e)))
            q=np.concatenate([d['metrics'][m] for d in ds])
            summary=row['all']
            assert len(e)==len(q)==n==summary['n_frames']
            assert (u.max(1)>=np.pi/4).sum()==summary['frame_fail_count']
            assert (u.max(1)<np.pi/18).sum()==summary['frame_all_lt10_count']
            assert (u>=3*np.pi/4).sum()==summary['block_ge135_count']
            assert np.allclose(q.mean(0),[summary[k] for k in ('PSNR','LPIPS_Alex','DINOv2_cosine')])
            assert np.isclose(np.percentile(q[:,0],5),summary['P5_PSNR'])
            assert sum(v['frame_fail_count'] for v in row['per_dataset'].values())==summary['frame_fail_count']
            assert sum(v['frame_fail_count'] for v in row['per_snr'].values())==summary['frame_fail_count']
            assert row['timing_key']==name
            for bs,nrep in [(1,40),(16,6)]:
                b=doc['timings'][name][f'batch{bs}']
                assert len(b['ms'])==nrep and min(b['ms'])>0 and b['peak']['reserved_GiB']<12
                assert np.allclose(np.percentile(b['ms'],[50,95]),[b['p50_ms'],b['p95_ms']])
    assert doc['peak_reserved_GiB']<12
    print('Verified 56,100 method-frames, 27 independent draw streams, 41 latency profiles.',
          'Peak GiB',doc['peak_reserved_GiB'],'max energy error',doc['max_abs_energy_error'])
if __name__=='__main__':
    check()
