"""Size matched IR grants using only charge statistics, never PSNR."""
from collections import defaultdict
import json,math
from matrix import AM,A3,S2,groups,match_key,read,R,file


def estimate(check=False):
    path = R/'match.json'
    grants = json.loads(path.read_text()) if path.exists() else {}
    target = dict(grants)
    report = {}
    for label,members in groups(defaultdict(lambda:0,grants)):
        if not any(j[0]==AM for j in members):
            continue
        comp = AM if check else A3
        subset = [j for j in members if j[0] in (S2,comp)]
        if any(not file(j).exists() for j in subset):
            raise RuntimeError(f'Missing charge evidence for {label}')
        _,_,reg,_,_,speed,k,_ = subset[0]
        key = match_key(reg,speed,k)
        ceiling = grants[key] if check else 1024
        def average(arm):
            v=[r['charged'] for j in subset if j[0]==arm for r in read(j)]
            return sum(v)/len(v)
        plh,ir = average(S2),average(comp)
        if not check or ir<plh:
            # Include one additional 8-RE step to absorb changes in the ACK mix.
            want = 8*math.ceil(ceiling*plh/ir/8)+8
            target[key]=max(target.get(key,0), min(1344,max(ceiling+8,want)))
            if check and ceiling>=1344:
                raise AssertionError((key,plh,ir))
        report[label]=dict(ceiling=ceiling,plh=plh,ir=ir,difference=ir-plh)
    if not check:
        assert len(target)==15
    path.write_text(json.dumps(target,indent=2,sort_keys=True)+'\n')
    with (R/'match_history.jsonl').open('a') as f:
        print(json.dumps(dict(check=check,data=report,next=target)),file=f)
    print(report,flush=True)
    return grants==target and check


if __name__=='__main__':
    import sys
    if not estimate('--check' in sys.argv):
        sys.exit(3)
