"""Codec and air-interface checks on one DAVIS calibration sequence."""
import json
from dataclasses import replace
import torch
from neural_r1.frozen import models
from neural_r1.s2_plh_codec import S2PLHCodec, same, pad_tb
from controller_r2 import FBLControllerR2, source_table
from link_r2 import air, images, run, phy, data


@torch.no_grad()
def verify():
    name = data.names('cal')[0]
    nets = models()
    codec = S2PLHCodec(nets=nets)
    _,x,_ = images('cal',name)
    for k in (1,2,3,4):
        pk,state = codec.encode(x[:1],None,0,idx=3,k=k)
        assert same(state,codec.decode(pk[0],None,None))
        if k<4:
            parts,_ = codec.encode(x[:1],None,0,k,3)
            assert pk[0]==parts[0]
    selected = []
    for n,db in ((48,9),(64,9),(48,15),(952,9)):
        c = FBLControllerR2(mono=True)
        c.observe(db)
        selected.append(c.select(5000,29,n,True).k)
    assert selected==[1,2,3,4]
    class OnlySplit(FBLControllerR2):
        def candidates(self,n):
            yield from ((mode,v) for mode,v in super().candidates(n) if mode.startswith('PLH'))
    ctrl = OnlySplit(split_no_rescue=True)
    ctrl.observe(9.)
    a = ctrl.select(5000,29,952,True,72)
    packets,_ = codec.encode(x[:1],None,0,a.cut,3)
    ch = phy.generate_channel_trace(name,'AWGN_15dB',T=1)[0]
    raw,d,r = air(a,packets,ch,(False,False))
    assert r['first'] and r['detail_sent'] and r['charged']==1024 and d is not None
    bad = replace(ch,g=ch.g*0)
    raw,d,r = air(a,packets,bad,(False,False))
    assert raw is None and d is None and not r['first'] and not r['retry']
    assert r['charged']==72+a.n1
    _,_,r2 = air(replace(a,mode='PLH',rescue=True),packets,bad,(False,False))
    assert r2['retry'] and r2['charged']==1024
    smoke = {}
    for arm in ('A1','A2','A2_FBL','A3_MatchedRE','PLH_NoRescue'):
        rows = run((arm,name,'TDLC_120kmh_8dB',1024,0,None,1,0.),nets,split='cal')
        if arm in ('A1','A2','A2_FBL'):
            assert all(row['mode']=='G0' for row in rows)
        assert not any(row['retry'] for row in rows if row['mode']=='PLH_NoRescue')
        smoke[arm] = dict(frames=len(rows),modes=sorted(set(row['mode'] for row in rows)))
    return dict(name=name,monolithic_roundtrip_k=selected,truncated_bytes_equal_base=True,
                split_ack_detail=True,split_nack_charged=r['charged'],rescue_nack_charged=r2['charged'],
                smoke=smoke)


if __name__=='__main__':
    result = verify()
    (data.HERE/'runtime/link_checks.json').write_text(json.dumps(result,indent=2))
