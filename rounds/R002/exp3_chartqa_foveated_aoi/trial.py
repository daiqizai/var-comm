"""Two-slot trials and development-only policy fitting."""
from pathlib import Path
from multiprocessing import Pool
import json
import time
import os

from vision import arguments, inputs, identity, save, dumps, digest
from codec import BUDGETS, cell, layout, unpack
from packets import Sender
from reader import reader, blind, finish, score, fuse, split

GRID = (0., .25, .5, .75, 1.)
ALPHA = {'K25':.25,'K50':.5,'K100':1.}
ACTIONS = ['E','X',*ALPHA]


def fingerprint():
    return {name:digest(Path(__file__).with_name(name).read_bytes())
            for name in ('vision.py','codec.py','packets.py','reader.py','trial.py')}


def packet(root, wire, tile=None, layout_bytes=0):
    sha = digest(wire)
    path = root/'wire'/sha
    if not path.exists():
        save_bytes = path.with_suffix(f".{os.getpid()}.partial")
        save_bytes.write_bytes(wire)
        save_bytes.replace(path)
    if not wire:
        raise ValueError('Empty packet')
    return dict(sha256=sha,n=len(wire),tile=tile,layout=layout_bytes)


def first_packets(tx, cap, out, actions):
    """TX commits to each strategy and fallback before any query is used."""
    a,b = tx.order[:2]
    overview, boxes = tx.send(cap)
    full, hi = tx.send(2*cap)
    top, local = tx.send(cap,a)
    states = {'U':(packet(out,full),hi,None,[]),
              'E':(packet(out,overview),boxes,a,[]),
              'X':(packet(out,top,a),local,b,[])}
    states['Blind'] = states['E']
    for k in actions:
        if k not in ALPHA:
            continue
        frame = layout(tx.clean,int(cap*ALPHA[k]))
        pixels, roi = tx.send(cap-len(frame),a)
        wire = frame+pixels
        labels, block = unpack(wire)
        if block != pixels:
            raise ValueError('Layout framing')
        states[k] = (packet(out,wire,a if block else None,len(frame)),
                     fuse(labels,roi),b if block else a,labels)
    return states


def online(tx, states, cap, query, out):
    result = {}
    for arm,(first,boxes,fallback,digital) in states.items():
        if arm=='U':
            ans = finish(boxes,[],query)
            result[arm] = dict(first=first,request=None,feedback_bytes=0,
                               minus=dict(second=None,answer=ans),plus=dict(second=None,answer=ans))
            continue
        if arm=='Blind':
            request = blind(query)
        else:
            _, request = reader(boxes,query)
            if arm=='X' and request==first['tile']:
                request = blind(query)
                if request==first['tile']:
                    request = request ^ 1
        feedback = bytes([request])
        if feedback[0]>15:
            raise ValueError("Not a four-bit request")
        record = dict(first=first,request=feedback[0],feedback_bytes=len(feedback))
        for branch,tile in [('minus',fallback),('plus',feedback[0])]:
            wire,extra = tx.send(cap,tile)
            record[branch] = dict(second=packet(out,wire,tile),
                                  answer=finish(boxes,extra,query,digital))
        result[arm] = record
    return result


def annotate(boxes, row):
    # Offline scoring only. Neither the accepted mask nor the target cells go to online().
    b,_ = reader(boxes,row['query'])
    ans = b.text if b else ''
    yes = bool(score(ans,row['label'])[0])
    targets = sorted({cell(o.x,o.y) for group in split(boxes) for o in group
                      if score(o.text,row['label'])[0]})
    return dict(clean_answer=ans,readable=yes,target_cells=targets,
                reason='strict_match' if yes else 'mismatch' if b else 'abstain')


def chart(job):
    args,group,caps,actions = job
    tx = Sender(args,group[0])
    samples = []
    for cap in caps:
        states = first_packets(tx,cap,args.out_dir,actions)
        for q in group:
            arms = online(tx, states, cap, q['query'],args.out_dir)
            samples.append(dict(**q,**annotate(tx.clean,q),budget=cap,
                                prior=tx.order[:2],arms=arms))
    return samples


def run_split(args, groups, role, caps, actions):
    rows = []
    groups = [g for g in groups if g[0]['role']==role]
    start = time.monotonic()
    with Pool(args.workers) as pool:
        for n,chunk in enumerate(pool.imap_unordered(chart,((args,g,caps,actions) for g in groups)),1):
            rows.extend(chunk)
            if n%25==0 or n==len(groups):
                print(role,n,'/',len(groups),'charts',round(time.monotonic()-start,1),'s',flush=True)
    return sorted(rows,key=lambda r:(r['budget'],r['qa_id']))


def calibrate(rows):
    candidates = {}
    for cap in BUDGETS:
        sample = [r for r in rows if r['budget']==cap and r['readable']]
        def means(arm):
            return [sum(score(r['arms'][arm][side]['answer'],r['label'])[0]
                        for r in sample)/len(sample) for side in ('minus','plus')]
        candidates[str(cap)] = {arm:means(arm) for arm in ['U',*ACTIONS]}
    # Calibrate the pixel bandwidth with equal weight on single and two-slot full views.
    def objective(cap):
        m = candidates[str(cap)]
        return (sum(m['U'])+sum(m['E']),cap)
    cap = max(BUDGETS,key=objective)
    curves = candidates[str(cap)]
    def pick(rho,options=ACTIONS):
        return max(options,key=lambda k:(1-rho)*curves[k][0]+rho*curves[k][1])
    policy = [pick(p) for p in GRID]
    return dict(budget=cap,alpha_arm=pick(.5,ALPHA),fixed=pick(.5),adaptive=policy,
                shuffled=policy[::-1],rho=GRID,cal_endpoints=candidates,
                calibration_ids=digest(dumps(rows).encode()),vision=identity(),source=fingerprint())


def jsonl(rows):
    return ''.join(dumps(r)+'\n' for r in rows)


def run(args):
    groups = inputs(args.manifest)
    out = args.out_dir
    (out/'wire').mkdir(exist_ok=True)
    cal_path = out/'calibration.json'
    if not args.eval_only:
        cal_rows = run_split(args,groups,'dev_cal',BUDGETS,ACTIONS)
        save(out/'cal_trials.jsonl',jsonl(cal_rows))
        cal = calibrate(cal_rows)
        save(cal_path,dumps(cal)+'\n')
    else:
        cal = json.loads(args.cal_file.read_bytes())
        if cal['source']!=fingerprint() or cal['vision']!=identity():
            raise ValueError('Frozen source or model mismatch')
        cal_rows = []
    print('Frozen choices', {k:cal[k] for k in ('budget','alpha_arm','fixed','adaptive')},flush=True)
    cap = cal['budget']
    actions = sorted({cal['alpha_arm'],cal['fixed'],*cal['adaptive']} & set(ALPHA))
    rows = [r for r in cal_rows if r['budget']==cap]
    rows += run_split(args,groups,'dev_eval',[cap],actions)
    save(out/'dev_per_sample.jsonl',jsonl(rows))
    filters = [{k:v for k,v in r.items() if k not in ('arms','prior','budget')} for r in rows]
    save(out/'dev_filter.jsonl',jsonl(filters))
    return rows,cal


if __name__=='__main__':
    run(arguments())
