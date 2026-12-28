"""Render locked scores. No data access or policy fitting."""
import json
from pathlib import Path


def write(out):
    s = json.loads((out/'summary.json').read_text())
    a = json.loads((out/'sanity_check.json').read_text())
    theory = a['theory']
    results = s['results']
    sel = s['selection']
    verdict = s['verdict']
    lines = []
    add = lines.append

    def table(header, rows):
        add('| '+' | '.join(header)+' |')
        add('|'+'---|'*len(header))
        for row in rows:
            add('| '+' | '.join(map(str,row))+' |')
        add('')

    def f(x):
        return f'{x:.8f}'

    def ci(row, scale=1):
        x,l,h = row
        return f'{scale*x:.6f} [{scale*l:.6f}, {scale*h:.6f}]'

    def verdict_word(b):
        return 'PASS' if b else 'FAIL'

    add(f"# R3-P2 · Credible disagreement · {s['mode']}\n")
    add(f"**{ 'PASS' if verdict['all_pass'] else 'KILL' }** with the real verifier on balanced routing. "
        f"Cost {sel['c']:.2f}, p* = {sel['p_star']:.2f}, calibration peaks {sel['peak_p']} for three and five uses.\n")
    table(['Gate','3 bits','5 bits','Joint'],[
        [g]+[verdict_word(verdict['by_code'][n].get(g,b)) for n in ('3','5')]+[verdict_word(b)]
        for g,b in verdict['gates'].items()])
    add('## Primary paired estimates\n')
    add('Positive differences favor the channel-aware policy. Hump differences are percentage points. '
        'Risk differences are absolute. Brackets give 95% paired bootstrap intervals.\n')
    table(['Bits','Peak minus .48 (pp)','Peak minus .02 (pp)','Local gain at p*','Blind gain, mixture','Matched gain, mixture'],
          [[n]+[ci(v['real']['paired'][k],100 if k.startswith('vs') else 1) for k in
                ['vs_48','vs_02','local_star','blind','matched']] for n,v in results['balanced'].items()])
    table(['Bits','Immediate gain (pp)','90% CI (pp)','Lower p','Upper p','TOST'],[
        [n,f(100*t['gain']),str([round(100*z,8) for z in t['ci90']]),f(t['p_lower']),f(t['p_upper']),
         verdict_word(t['passed'])] for n,v in results['balanced'].items() for t in [v['real']['tost']]])
    if s['mode']=='dev':
        add(Path('interpretation.md').read_text())
        actions = json.loads(Path('frozen/actions.json').read_text())
        add('### Primary verification budgets\n')
        table(['Bits','Common calibration rate','Aware dev rate','Blind-Matched dev rate'],[
            [n,f(actions[f'balanced|{n}|real']['budget']),f(m['Channel-Aware'][0]),f(m['Blind-Matched'][0])]
            for n,v in results['balanced'].items() for m in [v['real']['mixture']]])
    add('## A · Exact audit\n')
    add(f"Integer rational count enumeration vs full floating-point word enumeration, "
        f"maximum absolute discrepancy {theory['max_abs_error']:.4g}. "
        "Uniform Y, independent L and X given Y with accuracies .8 and .96. Cost .25 plus constant verifier error. "
        "The distance audit uses all 64 ordered pairs and the uniform three-state prior.\n")
    table(['Bits','p','s3','s2','Unverified error','Verify','Risk'],[
        [n,p]+[f"{r[k]:.12f}" if k in r else '—' for k in ('s3','s2','unverified','rate','risk')]
        for n,rows in theory['repetition'].items() for p,r in zip([.48,.38,.02],rows)])
    table(['Distance','Aware','Blind','Aware − blind'],[[d]+[f'{z:.12f}' for z in row]
          for d,row in theory['distance'].items()])
    table(['Residual % at .38, 3 bits','Verify','Risk'],[[e,f"{r['rate']:.12f}",f"{r['risk']:.12f}"]
          for e,r in theory['imperfect'].items()])
    add('## B and C · Real models\n')
    table(['Split','Task','N','L accuracy','X accuracy','V accuracy','L ≠ X count','V error given L ≠ X'],[
        [split,name,r['n']]+[f(x) for x in r['accuracy']]+[r['disagreements'],f(r['verifier_error_disagree'])]
        for split,rows in [('calibration',{k:v['cal_fit'] for k,v in a['cal_fit'].items()}),
                           ('evaluation',a['evaluation'])] for name,r in rows.items()])
    add('## Real and oracle curves\n')
    add('Rates, errors and risks are fractions. Immediate gain is the reduction in unverified error relative '
        'to Local-Unverified. Local gain uses Local-Only including optimal verification. '
        'Blind and matched gains subtract aware risk from the respective baseline risk.\n')
    for task,grid in results.items():
        add('### '+task+'\n')
        for n,policies in grid.items():
            add(f'**{n} bits**\n')
            r,o = [policies[k]['by_state'] for k in ('real','oracle')]
            def row(i,p):
                q,e,risk = r['Channel-Aware'][i]
                oq,_,orr = o['Channel-Aware'][i]
                return [p]+list(map(f,[q,e,risk,oq,orr,r['Local-Unverified'][i][1]-r['Unverified-Bayes'][i][1],
                     *[r[m][i][2]-risk for m in ('Local-Only','State-Blind','Blind-Matched')]]))
            table(['p','Verify','Error','Risk','Oracle verify','Oracle risk','Immediate gain',
                   'Local gain','Blind gain','Matched gain'],[row(i,p) for i,p in enumerate(s['states'])])
            table(['Uniform mixture','Verify','Error','Risk','Oracle verify','Oracle error','Oracle risk'],
                  [[m]+list(map(f,z+policies['oracle']['mixture'][m])) for m,z in policies['real']['mixture'].items()])
    add('## Speech uncertainty with the real verifier\n')
    table(['Bits','Resampling unit','Peak vs .48','Peak vs .02','Local at p*','Blind mixture','Matched mixture'],[
        [n,unit]+[ci(v['real'][key][k]) for k in ['vs_48','vs_02','local_star','blind','matched']]
        for n,v in results['speech'].items() for unit,key in [('utterance','paired'),('speaker','cluster')]])
    if s['mode']=='dev':
        add(Path('reproduction.md').read_text())
    add(f"Dev lock SHA-256 `{s['lock_sha256']}`. CSV SHA-256 `{s['csv_sha256']}`.\n")
    (out/'REPORT.md').write_text('\n'.join(lines))


if __name__=='__main__':
    write(Path('.'))
