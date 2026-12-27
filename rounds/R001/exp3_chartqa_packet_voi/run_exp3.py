"""Run the paired ChartQA development experiment. Requires Python 3.10+ and NumPy."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np

from packets import read_table, encode, decode, budget
from questions import parse
from verify_exp3 import verify
from receiver import (M, CR, COSTS, STATES, LINKS, POLICIES, FIXED, KILLER, SCALAR,
                      TRUE, SWAP, ORACLE, forecast, terminal, decisions, probs)

NBOOT = 2000
SEED = 342019
DEFAULT = .08


def digest(b):
    return hashlib.sha256(b).hexdigest()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def filter_dev(path, root, out):
    manifest = json.loads(path.read_bytes())
    if (manifest['experiment'], manifest['split']) != ('EXP-3', 'dev_explore'):
        raise ValueError('Expected EXP-3 dev_explore')
    items = manifest['items']
    assert len(items) == manifest['n_questions'] == len({r['qa_id'] for r in items})
    tables, audit, kept = {}, [], []
    for r in items:
        sha, q = r['table_sha256'], r['query']
        src = (root / r['table_relpath']).resolve()
        if not src.is_relative_to(root.resolve()) or src.suffix != '.csv':
            raise ValueError('Expected relative CSV path')
        raw = src.read_bytes()
        assert digest(raw) == sha
        if sha not in tables:
            s,x = read_table(raw)
            packets = encode(s,x)
            assert decode(packets[0])[0] == s
            tables[sha] = s,x,packets,budget(s,x,packets)
        s,x,packets,bits = tables[sha]
        rec = dict(qa_id=r['qa_id'], table_sha256=sha, query=q, label=r['label'])
        audit.append(rec)
        p = parse(s,q)
        if p is None:
            rec['status'] = 'unsupported_or_ambiguous'
            continue
        rec.update(op=p.op, dep_ids=p.ids)
        v = x[list(p.ids)]
        y = p.predict(v)
        if not np.isfinite(y) or (p.names and np.count_nonzero(v == v[y]) != 1):
            rec['status'] = 'tie_or_undefined'
            continue
        rec['exact_prediction'] = p.render(y)
        if not p.matches(rec['exact_prediction'], r['label']):
            rec['status'] = 'exact_mismatch'
            continue
        rec['full_prediction'] = terminal(packets[0],q,*packets[1:])['prediction']
        if not p.matches(rec['full_prediction'], r['label']):
            rec['status'] = 'fine_mismatch'
            continue
        rec['status'] = 'verified'
        kept.append((rec,packets,bits))
    (out/'dev_filter.jsonl').write_text(''.join(dump(a)+'\n' for a in audit))
    counts = Counter(a['status'] for a in audit)
    stat = dict(input_questions=len(items), input_tables=len(tables), outcomes=counts,
                parsed=len(items)-counts['unsupported_or_ambiguous'],
                exact_matches=counts['verified']+counts['fine_mismatch'],
                verified_questions=len(kept), survival_fraction=len(kept)/len(items),
                verified_tables=len({r['table_sha256'] for r,_,_ in kept}),
                operators=Counter(r['op'] for r,_,_ in kept))
    assert len(tables) == manifest['n_unique_tables']
    assert stat['verified_tables'] >= 100 and len(kept) >= 150
    return kept,tables,stat


def evaluate(item):
    # The offline scorer alone attaches labels and binary losses.
    rec,(z,a,b),bits = item
    q = rec['query']
    f = forecast(z,q)
    rules = {link:decisions(f,pair) for link,pair in LINKS.items()}
    p = parse(decode(z)[0],q)
    states = []
    for i in range(4):
        t = terminal(z,q,a if i & 1 else None,b if i & 2 else None)
        t['loss'] = int(not p.matches(t['prediction'],rec['label']))
        states.append(t)
    assert states[0]['e_hat'] == f['e0']
    return dict(qa_id=rec['qa_id'],table_sha256=rec['table_sha256'],bits=bits,
                visible=f, states=states, rules=rules)


def check_invariance(kept, tables):
    chosen, evidence, seen = [], [], set()
    for item in kept:
        rec,(z,a,b),_ = item
        sha, q = rec['table_sha256'], rec['query']
        if sha in seen:
            continue
        s,x,_,_ = tables[sha]
        _,lo,hi = decode(z)
        cols = np.array([j for _,j in s.cells])
        # Alter only non-extrema to preserve transmitted min/max. Exercise
        # both packets and at least one referenced slot in each test.
        movable = np.array([x[cols==j].min() < v < x[cols==j].max() for j,v in zip(cols,x)])
        if not movable[list(rec['dep_ids'])].any():
            continue
        alt = np.where(movable,lo+(hi-lo)*.371,x)
        z2,a2,b2 = encode(s,alt)
        if a == a2 or b == b2:
            continue
        assert z == z2
        # Exercise the scoring path too. Freeze fixed-rule selection, corrupt
        # both the label and source identity, vary the hidden packets, and
        # compare every non-oracle action for every unchanged observation.
        base = evaluate(item)
        fixed = fixed_rules([base])
        ref = list(records([base], fixed))
        fake = dict(rec, label='invalid', table_sha256='changed', qa_id='changed')
        for aa,bb,unchanged in ((a2,b2,[0]),(a2,b,[0,2]),(a,b2,[0,1]),(a,b,[0,1,2,3])):
            other = evaluate((fake,(z2,aa,bb),{}))
            assert base['visible'] == other['visible'] and base['rules'] == other['rules']
            for i in unchanged:
                for field in ('prediction','certified','e_hat'):
                    assert base['states'][i][field] == other['states'][i][field]
            for first,second in zip(ref,records([other],fixed)):
                if not first['oracle']:
                    for k,o in first['sweep'].items():
                        changed = second['sweep'][k]
                        assert o['wait'] == changed['wait']
                        assert all(o['actions'][i] == changed['actions'][i] for i in unchanged)
        # In the exact-evidence limit, the executor recovers the verified answer.
        p = parse(s,q)
        assert p.render(p.predict(x[list(p.ids)])) == rec['exact_prediction']
        chosen.append(item)
        seen.add(sha)
        evidence.append(dict(qa_id=rec['qa_id'],changed_slots=int(np.sum(x!=alt)),
                             base_sha256=digest(z),both_enhancements_changed=True))
        if len(chosen) == 4:
            break
    assert len(chosen) == 4
    return chosen,evidence


def outcome(loss, reject, wait, cost, weights):
    w = weights if wait else np.array([1.,0.,0.,0.])
    err, abstain = float(w @ (loss * ~reject)),float(w @ reject)
    return dict(wait=int(wait), reject=abstain, wrong=err, risk=err+CR*abstain+cost*wait)


def fixed_rules(samples):
    # One dev-wide rule per cost, shared by both regimes.
    answers, waits = [],[]
    for row in samples:
        loss = np.array([v['loss'] for v in row['states']])
        reject = np.array([v['e_hat'] > CR for v in row['states']])
        answers.append(loss[0])
        for pair in LINKS.values():
            waits.append(probs(*pair) @ np.where(reject, CR, loss))
    result = {}
    for cost in COSTS:
        risks = dict(answer=float(np.mean(answers)),wait=float(np.mean(waits)+cost),reject=CR)
        result[str(cost)] = dict(selected=min(risks,key=risks.get),risks=risks)
    return result


def records(samples, fixed):
    for row in samples:
        states = row['states']
        loss = np.array([v['loss'] for v in states])
        mc = np.array([v['e_hat'] > CR for v in states])
        interval = np.array([not v['certified'] for v in states])
        for link,pair in LINKS.items():
            w = probs(*pair)
            dep,gains = row['rules'][link]
            for pol in POLICIES:
                sweep = {}
                for c in COSTS:
                    key = str(c)
                    reject = mc
                    if pol == ORACLE:
                        reject = loss.astype(bool)
                        terminal_cost = CR*loss
                        wait = terminal_cost[0] > c+w@terminal_cost
                    elif pol == FIXED:
                        rule = fixed[key]['selected']
                        wait = rule == 'wait'
                        if not wait:
                            reject = np.full(4,rule == 'reject')
                    else:
                        wait = gains[pol] > c
                        if pol == KILLER:
                            reject = interval
                    o = outcome(loss,reject,wait,c,w)
                    o['actions'] = ['Reject' if t else 'Answer' for t in reject]
                    if pol == KILLER:
                        o['risk_with_mc_terminal'] = outcome(loss,mc,wait,c,w)['risk']
                    sweep[key] = o
                yield dict(qa_id=row['qa_id'],table_sha256=row['table_sha256'],
                           regime=link,policy=pol,oracle=pol==ORACLE,p_A=pair[0],p_B=pair[1],
                           bits=row['bits'],states=dict(zip(STATES,states)),visible=row['visible'],
                           p_dep=dep if pol==KILLER else None,wait_score=gains.get(pol),
                           sweep=sweep)


def replay(path, expected):
    """Independently integrate logged actions, losses and link probabilities."""
    rows,delta = [],0.
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            a,b = row['p_A'],row['p_B']
            assert (a,b) == LINKS[row['regime']]
            for k,o in row['sweep'].items():
                err = rej = 0.
                for i,state in enumerate(STATES):
                    prob = (a if i&1 else 1-a)*(b if i&2 else 1-b) if o['wait'] else float(i==0)
                    if o['actions'][i] == 'Reject':
                        rej += prob
                    else:
                        err += prob*row['states'][state]['loss']
                risk = float(k)*o['wait'] + CR*rej + err
                delta = max(delta,abs(risk-o['risk']),abs(rej-o['reject']),abs(err-o['wrong']))
                o.update(risk=risk,wrong=err,reject=rej)
            rows.append(row)
    assert len(rows) == len(expected)
    for k in map(str,COSTS):
        for pol in POLICIES:
            for link in LINKS:
                def group(data):
                    return [r['sweep'][k]['risk'] for r in data if r['policy']==pol and r['regime']==link]
                delta = max(delta, abs(float(np.mean(group(rows))-np.mean(group(expected)))))
    assert delta < 1e-12
    return rows,delta


def log_run(items, path):
    samples = [evaluate(item) for item in items]
    assert all(s['states'][-1]['loss']==0 for s in samples)
    fixed = fixed_rules(samples)
    data = list(records(samples,fixed))
    with path.open('w') as f:
        for row in data:
            f.write(dump(row)+'\n')
    rows,delta = replay(path,data)
    return rows,fixed,delta


def ci(values):
    return [float(v) for v in np.quantile(values,[.025,.975])]


def summarize(rows):
    # Sample whole tables with replacement. All questions, policies, and both
    # regimes of a sampled table have the same multiplicity in every replicate.
    grouped = {}
    for r in rows:
        key = (r['table_sha256'], r['qa_id'])
        slot = (r['policy'],r['regime'])
        cells = grouped.setdefault(key,{})
        assert slot not in cells
        cells[slot] = r
    assert all(len(v)==len(POLICIES)*len(LINKS) for v in grouped.values())
    hashes,ix = np.unique([sha for sha,_ in grouped],return_inverse=True)
    n = len(hashes)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(n,np.full(n,1/n),size=NBOOT)
    weights = counts[:,ix].astype(float)
    weights /= weights.sum(axis=1,keepdims=True)
    refs = [v[TRUE,'Link_AB'] for v in grouped.values()]
    bits = {r['table_sha256']: r['bits'] for r in refs}
    matrix = {k:np.array([bits[h][k] for h in hashes]) for k in refs[0]['bits']}
    z = matrix['bits_Z']
    extra = matrix['bits_A']+matrix['bits_B']
    assert np.array_equal(matrix['bits_A'],matrix['bits_B'])
    assert np.array_equal(z,matrix['bits_Z_header']+matrix['bits_Z_indices']+matrix['bits_Z_pad'])
    band = dict(tables=n,means={k:float(x.mean()) for k,x in matrix.items()},
                medians={k:float(np.median(x)) for k,x in matrix.items()})
    protected = matrix['bits_Z_crc_fec']
    digital = matrix['lossless_fec_bits']
    band['equal_protection'] = dict(
        Z_smaller_tables=int((protected<digital).sum()),
        Z_tied_tables=int((protected==digital).sum()),
        aggregate_Z_ratio=float(protected.sum()/digital.sum()),
        aggregate_Z_ratio_ci95=ci((counts@protected.astype(float))/(counts@digital.astype(float))))
    for codec in ['lossless_zlib_bits','lossless_crc_bits','lossless_fec_bits']:
        size = matrix[codec]
        band[codec] = dict(Z_smaller_tables=int((z<size).sum()),
                           full_progressive_smaller_tables=int((z+extra<size).sum()),
                           aggregate_Z_ratio=float(z.sum()/size.sum()),
                           aggregate_Z_ratio_ci95=ci((counts@z.astype(float))/(counts@size.astype(float))))
    states = {}
    for state in STATES:
        v = [r['states'][state] for r in refs]
        e = np.array([a['loss'] for a in v])
        states[state] = dict(errors=int(e.sum()),error_rate=float(e.mean()),ci95=ci(weights@e),
                             certified=int(sum(a['certified'] for a in v)),
                             certified_errors=int(sum(a['certified']*a['loss'] for a in v)))
    assert states[STATES[-1]]['errors']==0
    sweep = {}
    for k in map(str,COSTS):
        def values(pol,metric):
            return np.array([[v[pol,link]['sweep'][k][metric] for link in LINKS]
                             for v in grouped.values()],dtype=float)
        def report(x):
            return dict(mean=float(x.mean()),ci95=ci(weights@x))
        def comparison(base,adaptive):
            gap = base-adaptive
            rel = float(gap.mean()/base.mean())
            interval = ci((weights@gap)/(weights@base))
            return dict(risk_reduction=report(gap),relative_reduction=rel,ci95=interval,
                        passes_5pct_and_ci=bool(rel>=.05 and interval[0]>0))
        risk = {p:values(p,'risk').mean(1) for p in POLICIES}
        waits = {p:values(p,'wait') for p in POLICIES}
        rev = waits[ORACLE][:,0] != waits[ORACLE][:,1]
        policies = {}
        for pol in POLICIES:
            wait = waits[pol]
            match = rev & (wait==waits[ORACLE]).all(1)
            den = weights@rev
            reversal = dict(oracle_reversals=int(rev.sum()),correct=int(match.sum()),
                            joint=report(match),conditional=None,conditional_ci95=None)
            if rev.any():
                reversal.update(conditional=float(match.sum()/rev.sum()),
                                conditional_ci95=ci((weights@match)[den>0]/den[den>0]))
            policies[pol] = dict(
                risk=report(risk[pol]), wait=report(wait.mean(1)),
                reject=report(values(pol,'reject').mean(1)),
                wrong=report(values(pol,'wrong').mean(1)),
                regret=report(risk[pol]-risk[ORACLE]),
                reversal_rate=report(wait[:,0]!=wait[:,1]),correct_reversal=reversal,
                by_regime={link:{metric:report(values(pol,metric)[:,i])
                                for metric in ('risk','wait','reject','wrong')}
                           for i,link in enumerate(LINKS)})
            assert np.min(risk[pol]-risk[ORACLE]) >= -1e-12
        comp = {p:comparison(risk[p],risk[TRUE]) for p in POLICIES if p not in (TRUE,ORACLE)}
        passes = all(comp[p]['passes_5pct_and_ci'] for p in (KILLER,SCALAR,SWAP))
        shared = values(KILLER,'risk_with_mc_terminal').mean(1)
        sweep[k] = dict(policies=policies,true_vs=comp,passes_joint_mmi=passes,
                        sensitivity_killer_with_mc_terminal=dict(risk=report(shared),
                                                               true_vs=comparison(shared,risk[TRUE])))
    return band,states,sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','chartqa_root','out_dir','summary_out'):
        parser.add_argument('--'+key,required=True,type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Verification requires assertions enabled')
    out = args.out_dir
    out.mkdir(parents=True,exist_ok=True)
    kept,tables,stat = filter_dev(args.manifest,args.chartqa_root,out)
    print(dump(stat),flush=True)
    selected,evidence = check_invariance(kept,tables)
    pre,_,pre_delta = log_run(selected,out/'preflight.jsonl')
    assert len(pre)==4*2*7 and all(r['states'][STATES[-1]]['loss']==0 for r in pre)
    assert all(r['states'][STATES[-1]]['certified'] and r['states'][STATES[-1]]['e_hat']==0 for r in pre)
    print('Preflight passed',pre_delta,flush=True)
    path = out/'dev_per_sample.jsonl'
    rows,fixed,delta = log_run(kept,path)
    band,states,sweep = summarize(rows)
    primary = sweep[str(DEFAULT)]
    summary = dict(
        experiment='EXP-3',split='dev_explore',filter=stat,manifest_sha256=digest(args.manifest.read_bytes()),
        code_sha256={p.name:digest(p.read_bytes()) for p in Path(__file__).parent.glob('*.py')},
        runtime=dict(python=sys.version.split()[0],numpy=np.__version__,zlib=zlib.ZLIB_RUNTIME_VERSION),
        preflight=dict(n=4,invariance=evidence,full_certified=True,max_abs_replay_delta=pre_delta),
        log=dict(records=len(rows),sha256=digest(path.read_bytes()),max_abs_replay_delta=delta,
                 filter_sha256=digest((out/'dev_filter.jsonl').read_bytes())),
        design=dict(links=LINKS,c_r=CR,primary_c_w=DEFAULT,outer_draws=M,inner_draws=M,
                    bootstrap=dict(cluster='table_sha256',replicates=NBOOT,seed=SEED,
                                   interval='percentile 95%',weight='equal QA, paired regimes'),
                    oracle='Oracle-PostHoc uses realized state losses for diagnosis only'),
        bit_budget=band,state_losses=states,best_fixed=fixed,
        primary=dict(c_w=DEFAULT,passes_joint_mmi=primary['passes_joint_mmi'],
                     true_vs=primary['true_vs'],risks={p:d['risk'] for p,d in primary['policies'].items()}),
        sweep=sweep)
    summary['log']['independent_replay_max_abs_delta'] = verify(out,summary)
    args.summary_out.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(dump(summary['primary']))


if __name__ == '__main__':
    main()
