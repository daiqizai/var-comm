"""Deterministic controls and synthetic PPV feedback. No test video is loaded."""
from collections import Counter
import json
import sys
import numpy as np
from arena_r1 import phy_r1 as phy
from neural_r1.fbl_theory import ppv,offsets
from controller_r2 import FBLControllerR2,A2_FBL,ETAS,split,source_table
from olla_r2 import CalibratedOLLA
from run_audit import CELLS,ds


def synthetic(job):
    regime,n,arm,seed = job
    ctrl = FBLControllerR2(mono=arm=='A3')
    tr = phy.generate_channel_trace('synthetic_check',regime,n_re=n,seed_idx=seed)
    rng = np.random.default_rng(811+seed)
    hist = Counter()
    holds = 0
    biases,qs = [],[]
    for t,ch in enumerate(tr):
        ctrl.observe_channel(ch)
        idr = t%30==0
        a = ctrl.select(5000 if idr else 1000,29-t%30,ch.budget.n_data,idr,ch.budget.n_pilot)
        u = rng.random()
        first = u>=ppv(ch.actual_db,8*a.caps[0],a.n1,offsets()[a.mcs,0])
        hold = not first and (not a.rescue or u<ppv(
            ch.actual_db,8*a.caps[0],a.n1+a.n2,offsets()[a.mcs,1]))
        holds += int(hold)
        ctrl.feedback(a,first)
        hist[a.mode]+=1
        biases.append(ctrl.bias)
        qs.append(ctrl.process)
        assert 0<=a.hold_prob+a.base_prob<=1+1e-12
        assert a.n1+a.n2==ch.budget.n_data and a.expected_re<=n+1e-8
        if arm=='A3':
            assert a.cut==0
    if regime in phy.AWGN:
        assert not any(qs[1:]) and abs(biases[-1])<1e-9
    return dict(regime=regime,grant=n,seed=seed,arm=arm,holds=holds,frames=len(tr),
                modes=hist,peak_abs_bias=max(map(abs,biases)),final_bias=biases[-1],
                q2=qs[1],peak_q=max(qs))


def checks():
    sys.path.insert(0,str(ds.R1.parents[1]/'eval_r1/conv_baselines'))
    from std_arms_r1 import OLLAR1
    steps = 0
    for r,n in CELLS:
        a,b = CalibratedOLLA(n),OLLAR1()
        for i,ch in enumerate(phy.generate_channel_trace('olla_unit',r,n_re=n)):
            assert a.select(ch)==b.select(ch)
            a.update(i<60)
            b.update(i<60)
            assert a.offset==b.offset
            steps += 1
    mono = FBLControllerR2(mono=True)
    assert list(mono.candidates(952))==[('G0',952)]+[('IR',split(952,e)) for e in ETAS]
    assert list(A2_FBL().candidates(952))==[('G0',952)]
    for cut in range(1,4):
        y = source_table(True,cut,4,1.,4)
        z = source_table(True,0,cut,1.,4)
        assert np.array_equal(y[:,[1,4,7]],z[:,[0,3,6]])
    mono.observe(9.)
    mono.observe(9.)
    assert mono.process==0
    mono.observe(-3.)
    assert mono.process>=1
    # Force each no-rescue candidate without changing the actual solver.
    class OnlySplit(FBLControllerR2):
        def candidates(self,n):
            yield from ((mode,v) for mode,v in super().candidates(n) if mode.startswith('PLH'))
    c = OnlySplit(split_no_rescue=True)
    c.observe(9.)
    a = c.select(5000,29,idr=True,n_pilot=72)
    assert not a.rescue and a.hold_prob==a.first_bler
    assert abs(a.expected_re-(1024-a.first_bler*a.n2))<1e-8
    return dict(olla_exact_decisions_and_offsets=steps,ir_grid=ETAS,mono_stage_tables=[1,2,3,4],
                no_rescue_charge=True,g0_only=True,step_q=mono.process)


if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as pool:
        rows = pool.map(synthetic,[(r,n,a,s) for r,n in CELLS for a in ('A3','PLH')
                                   for s in range(5 if r=='AWGN_9dB' and n==1024 else 1)])
    (ds.HERE/'runtime/synthetic.json').write_text(json.dumps(dict(checks=checks(),synthetic=rows),indent=2))
