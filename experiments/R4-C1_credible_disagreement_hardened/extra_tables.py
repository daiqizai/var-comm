from seal import *
import csv
from collections import defaultdict
from analysis import csvfile
import numpy as np
def supplement(root=ROOT):
    grouped=defaultdict(list)
    for r in csv.DictReader(open(root/'traffic_raw.csv')):
        idx=tuple(r[k] for k in ['traffic','n','code','L','kind'])
        grouped[idx].append([float(r[k]) for k in ['count','adjacent','call','mse','bias','logloss']])
    rows=[]
    for (traffic,n,code,L,kind),z in grouped.items():
        a=np.array(z)
        assert a[:,0].sum()==3100
        adj,call,mse,bias,logloss=np.average(a[:,1:],axis=0,weights=a[:,0])
        rows.append(dict(traffic=traffic,n=n,code=code,L=L,kind=kind,adjacency=adj,
                         call=call,mse=mse,bias=bias,state_logloss=logloss))
    csvfile('traffic',rows)
    ledger=[]
    for r in csv.DictReader(open(root/'ledger.csv')):
        n,L,payload,pilots,meta=[int(r[k]) for k in ['n','L','payload','pilots','oracle_metadata_if_signaled']]
        name=r['scenario'];aw='/analog/' in name or '/bpsk/' in name
        rate=float(r['call']);v=float(r['verifier_ms_per_call'])
        # Codebooks and schedule are fixed across packets. No run-time selection signal.
        r.update(codebook_bits=0,synchronization_bits=0,feedback_bits=0,retransmissions=0,request_bits=0,response_bits=0,
                 request_and_response_link_ms=0,wait_ms_per_packet=rate*v,noise_estimation_pilots=0,
                 awgn_block_energy=payload if aw else 0,awgn_noise='known grid, integrated at RX' if aw else '',
                 bits_if_oracle_signaled=payload+pilots+meta,uses_per_packet=(payload+pilots)/L)
        ledger.append(r)
    csvfile('resources',ledger)
    summary=json.load(open(root/'summary.json'))
    rows=[]
    for r in summary['oos']:
        n=r['n'];key='oos/'+str(int(r['scenario']=='operational'))
        l=next(a for a in ledger if a['scenario']==key and int(a['n'])==n)
        v=float(l['verifier_ms_per_call'])
        rows.append(dict(scenario=r['scenario'],n=n,payload=n,pilot=0,oracle_metadata_if_signaled=3,
                         call=r['verify'],encoder_ms=l['encoder_ms'],decoder_ms=l['decoder_ms'],
                         wait_ms_per_packet=v*r['verify'],verifier_ms_per_call=v))
    csvfile('oos_resources',rows)
    rows=[]
    p=json.load(open(root/'predev.json'))['policy']
    for code in ['rep','scalar','jscc']:
        for n in [3,5]:
            info=p[f'128/{code}/{n}']
            for j,prob in enumerate([.48,.44,.38,.30,.20,.10,.02]):
                vals=np.array(info['cal'])[:,j]
                rows.append(dict(code=code,n=n,p=prob,immediate=vals[1,3]-vals[2,3],
                    local_gain=vals[1,2]-vals[2,2],call=vals[2,0],selected=j==info['star'],peak=j==info['peak']))
    csvfile('selection',rows)
if __name__=='__main__':
    install('extras_access.json')
    supplement()
