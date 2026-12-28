"""Recreate LOSO fit partitions with frozen models. Verify speaker resampling."""
import sys
import itertools
import run_experiment as run
import numpy as np
import pandas as pd
from views import quant,DIGITS


def main():
    access = run.Access(True)
    sys.addaudithook(access.audit)
    lock = run.json.loads(run.LOCK.read_text())
    raw = run.AUDIO_DEV.read_bytes()
    assert run.hashlib.sha256(raw).hexdigest()==lock['input_sha256'][run.AUDIO_DEV.name]
    rows = run.json.loads(raw)
    features = run.acoustic(rows,run.WAV,run.DEV_SPEAKERS,access.register)
    names = np.array([r['file'] for r in rows])
    speakers = np.array([r['speaker'] for r in rows])
    partitions = []
    for target,digits in DIGITS.items():
        file = run.FROZEN/('speech_'+target+'.joblib')
        assert run.digest(file)==lock['artifacts'][str(file.relative_to(run.ROOT))]
        saved = run.joblib.load(file)
        y = np.array([int(r['digit'] in digits) for r in rows])
        for fold,held in enumerate(run.DEV_SPEAKERS):
            models,tables = saved[held]
            fit = speakers!=held
            for k in (2,4):
                s,t = [quant(clf.decision_function(x),cut,k) for (clf,cut),x in zip(models,features)]
                counts = np.zeros((2,k,k),int)
                np.add.at(counts,(y[fit],s[fit],t[fit]),1)
                assert np.array_equal(counts,tables[k])
                partitions.append(pd.DataFrame(dict(target=target,bins=k,fold=fold,held=held,
                    unit_id=names,speaker=speakers,fit=fit,Y=y,S=s,T=t)))
    part = pd.concat(partitions)
    keys = ['target','bins','fold','Y','S','T']
    dec = pd.read_csv('decoder_tables.csv').query("dataset=='FSDD'").set_index(keys)
    assert part[part.fit].groupby(keys).size().reindex(dec.index,fill_value=0).eq(dec['count']).all()
    unit = pd.read_csv('per_unit_results.csv',dtype={'unit_id':str,'speaker':str},
                       usecols=['dataset','target','bins','fold','unit_id','speaker','p','Y','S','T'])
    held = unit[(unit.dataset=='FSDD')&(unit.p==.75)]
    assert len(held.merge(part[~part.fit],on=keys+['unit_id','speaker'],validate='one_to_one'))==len(held)==16000
    cols = ['target','bins','p']
    speech = pd.read_csv('speaker_summary.csv')
    scores = pd.read_csv('family_summary.csv').query("dataset=='FSDD'").set_index(cols)
    idx = np.array(list(itertools.product(range(4),repeat=4)))
    for key,group in speech.groupby(cols):
        assert len(group)==4 and (group.n==500).all()
        for m in run.DIFS:
            vals = group[m].to_numpy()
            ref = scores.loc[key]
            assert abs(vals.mean()-ref[m])<1e-12
            q = np.percentile(vals[idx].mean(1),[2.5,97.5])
            assert np.allclose(q,[ref[m+'_cluster_lo'],ref[m+'_cluster_hi']],atol=1e-12,rtol=0)
    assert access.holdout==0 and len(access.opens)==2001
    part.to_csv('speech_partitions.csv',index=False)
    print('PASS. 32 speech tables, 16000 held predictions, 96 cluster intervals, zero holdout opens.')


if __name__=='__main__':
    main()
