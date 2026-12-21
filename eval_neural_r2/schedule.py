import os,time,sys,subprocess,queue,threading,traceback
from plan import *
def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=1)+'\n')
    tmp.replace(path)
def match_step():
    # Decisions use charged RE sums only. Never look at outcome or quality.
    history={}
    peaks={}
    missing={}
    for label,js in groups({}):
        cohort=[j for j in js if j.arm==M]
        if not cohort:continue
        def total(batch):
            return sum(sum(row['charged'] for row in j.read()['rows']) for j in batch)
        target=total([j for j in js if j.arm==S])
        hist=history[label]=[]
        nominal=peak=cohort[0].peak
        while True:
            members=[j._replace(peak=peak) for j in cohort]
            if peak==nominal:
                for j in members:
                    if not j.path().exists():
                        d=j._replace(arm=A3).read()
                        d.update(job=j,identical_to=j._replace(arm=A3).key())
                        save(j.path(),d)
            if any(not j.path().exists() for j in members):
                missing.update({j:None for j in members if not j.path().exists()})
                break
            measured=total(members)
            count=len(members)*ds.SPECS[members[0].suite][0]
            hist.append(dict(peak=peak,frames=count,mean_RE_S2=target/count,mean_RE_A3=measured/count,
                             difference=(measured-target)/count))
            if measured>=target:
                peaks[label]=peak
                break
            peak=8*((peak*target+8*measured-1)//(8*measured))+8
    save(D/'matches.json',dict(peaks=peaks,history=history))
    return list(missing)
def worker():
    from wireless import run,dump
    for line in sys.stdin:
        j=Job(*json.loads(line))
        try:
            t=time.monotonic()
            dump(j.path(),run(j))
            print('DONE',j.key(),round(time.monotonic()-t,3),flush=True)
        except Exception:
            traceback.print_exc()
            print('FAILED',j.key(),flush=True)
def driver(initial=jobs, advance=match_step, log_prefix="link"):
    batches=queue.Queue()
    failed=[]
    def process(i):
        gpu=str(1+2*(i%2))
        with open(D/f'logs/{log_prefix}{i}','a',buffering=1) as log:
            p=subprocess.Popen([sys.executable,'-u','schedule.py','worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
               stderr=log,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
            while True:
                batch=batches.get()
                if batch is None:
                    p.stdin.close()
                    p.wait()
                    return
                try:
                    for j in batch:
                        if j.path().exists():continue
                        p.stdin.write(json.dumps(j)+'\n')
                        p.stdin.flush()
                        while True:
                            line=p.stdout.readline()
                            if not line:raise RuntimeError(f'worker {i} exited')
                            log.write(line)
                            if line.startswith('FAILED'):failed.append(j);break
                            if line.startswith('DONE'):break
                except Exception:
                    traceback.print_exc(file=log)
                    failed.extend(batch)
                finally:batches.task_done()
    threads=[threading.Thread(target=process,args=(i,),daemon=True) for i in range(6)]
    for t in threads:t.start()
    pending=initial()
    try:
        while pending:
            missing=[j for j in pending if not j.path().exists()]
            print('phase',len(missing),'jobs',time.ctime(),flush=True)
            # Keep adjacent arms on a shared trace. Epochs are independently resumable.
            from itertools import groupby
            for _,g in groupby(missing,lambda j:(j.suite,j.name,j.seed,j.reg,j.peak,j.rx,j.k,j.speed)):
                batches.put(list(g))
            batches.join()
            if failed:raise RuntimeError(f'failed jobs {len(failed)} first {failed[:3]}')
            pending=advance()
    finally:
        for t in threads:batches.put(None)
        for t in threads:t.join()
    print('completed',time.ctime(),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:worker()
    else:driver()
