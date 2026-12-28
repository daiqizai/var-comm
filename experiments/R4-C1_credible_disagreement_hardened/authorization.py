"""Single-shot entry. External controller must pin the authorization digest.
This module is not imported in development. No path discovery or fallback.
"""
from seal import *
import hmac
def require(ok):
    if not ok:raise SystemExit('confirmation denied')
def confirm(path):
    require(path is not None and sys.flags.optimize==0)
    digest=os.environ.get('R4_TRUSTED_AUTH_SHA256','')
    require(bool(re.fullmatch('[0-9a-f]{64}',digest)))
    require(path.is_absolute() and not path.is_symlink() and not path.resolve().is_relative_to(ROOT))
    raw=path.read_bytes()
    require(hmac.compare_digest(hashlib.sha256(raw).hexdigest(),digest))
    grant=json.loads(raw)
    require(grant['scope']=='R4-C1' and grant['mode']=='confirm' and grant['single_shot'] is True
            and grant['coordinated_release'] is True and time.time()<grant['expires_unix'])
    require(sha('dev_lock.json')==grant['dev_lock_sha256'])
    lock=json.load(open('dev_lock.json'))
    require(lock['python']==sys.version and os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    from importlib.metadata import version
    require(all(version(k)==v for k,v in lock['versions'].items()))
    require(lock['eligible'] is True and lock['replay_verified'] is True)
    for k,v in lock['artifacts'].items():
        p=ROOT/k
        require(p.resolve().is_relative_to(ROOT) and not p.is_symlink() and sha(p)==v)
    require(all(json.load(open('summary.json'))['gates'].values()))
    require(grant['overlap_attested'] is True)
    for k in ['text','speech']:
        require(re.fullmatch('[0-9a-f]{64}',grant[k]['sha256']) and Path(grant[k]['path']).is_absolute())
    # Consume before any confirmation IO, including on partial runs.
    with open('confirmation.consumed','x') as f:
        f.write(digest+'\n');f.flush();os.fsync(f.fileno())
    out=ROOT/'confirmation';out.mkdir()
    allowed_inputs={str(Path(grant[k]['path'])) for k in ['text','speech']}
    access=[]
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        p=os.path.abspath(os.fsdecode(args[0]))
        access.append([p,args[1]])
        if 'external_datasets/' in p:require(p in allowed_inputs)
        if args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            require(p.startswith(str(out)+'/') or p=='/dev/null')
    sys.addaudithook(guard)
    os.chdir(out)
    def finish():
        write('audit_access.json',access.copy())
        for p in out.iterdir():
            if p.is_file():p.chmod(0o444)
        out.chmod(0o555)
    atexit.register(finish)
    from experiment import evaluate_text,evaluate_speech
    from datafit import textscore,acoustic,softmax,clock
    from records import Writer,read
    from analysis import analyze
    import numpy as np,pickle
    frozen=lambda k:pickle.load(open(ROOT/(k+'.pkl'),'rb'))
    models,labels=frozen('text_models')
    policy,oc,T=frozen('calibration')
    def fetch(key,N):
        b=Path(grant[key]['path']).read_bytes()
        require(hashlib.sha256(b).hexdigest()==grant[key]['sha256'])
        a=json.loads(b);require(len(a)==N)
        return a
    rows=fetch('text',5493)
    bundle,_,timing=textscore(rows,models,labels,T)
    writer=Writer()
    evaluate_text(writer,bundle,policy,oc,timing)
    # Fixed fold deployed on both unseen speakers, no confirmation fitting.
    bank=fetch('speech',1000); speech_policy={}
    speakers=sorted(set(r['speaker'] for r in bank))
    require(len(speakers)==2 and not set(speakers)&set(SPK))
    fold=SPK[0]
    bundle=frozen('speech_'+fold)[-1]
    for sp in speakers:
        require(bool(re.fullmatch('[a-z]+',sp)))
        start=clock();X=[];y=[]
        for row in bank:
            if row['speaker']!=sp:continue
            require(row['file']==f"{row['digit']}_{sp}_{row['idx']}.wav")
            file=WAV/row['file']
            require(file.resolve().parent==WAV)
            allowed_inputs.add(str(file))
            b=file.read_bytes()
            require(hashlib.sha256(b).hexdigest()==row['sha256'])
            X.append(acoustic(b));y.append(row['digit']%2)
        require(len(y)==500)
        features=list(map(np.array,zip(*X)))
        ms=(clock()-start)*2;tim=[];pred=[]
        for j,(model,temp) in enumerate(bundle):
            start=clock();x=features[min(j,2)]
            z=np.log(model.predict_proba(x)+1e-15) if j==4 else model.decision_function(x)
            pred.append(z/temp);tim.append((clock()-start)*2)
        v=np.mean([softmax(z,axis=1)[:,1::2].sum(1) for z in pred[2:]],0)>.5
        speech_policy[sp]=frozen('speech_policy')[fold]
        evaluate_speech(writer,sp,np.stack([y,*pred[:2],v],1),speech_policy[sp],
                        dict(features=ms,local=tim[0],remote=tim[1],v=sum(tim[2:])))
    writer.close()
    data,err=read()
    result=analyze(data,policy,speech_policy,err<1e-12,True,frozen_power=ROOT/'power.csv')
    result.update(mode='confirm',authorization_hash=digest)
    write('summary.json',result)
