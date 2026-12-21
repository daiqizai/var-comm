import os,time,traceback,json
from collections import OrderedDict,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import cv2
from suites import matrix,figure,BASE,JOBS,STAGE,ARMS,ds,phy,CODEC,dump,VVC
from std_arms_r1 import run_link

def batch(items):
    first=items[0][1]
    frames=ds.frames(first['split'],first['name'])
    index=OrderedDict()
    traces=OrderedDict()
    for k,j in items:
        if (JOBS/(k+'.json')).exists() or (STAGE/(k+'.json')).exists(): continue
        params={field:j[field] for field in ('name','regime','n_re','nr_rx','rx_csi','seed_idx','K1_delay')}
        q=tuple(params.values())
        start=time.monotonic()
        if q not in traces:
            traces[q]=phy.generate_channel_trace(**params,T=len(frames))
            if len(traces)>5: traces.popitem(last=False)
        log,out,yuv,stats=run_link(j,frames,traces[q],index)
        frame=figure(j)
        if frame is not None:
            p='hd_frames_conv/{}_{}_{}_f{:02}.png'.format(j['arm'],j['name'],j['regime'],frame)
            assert cv2.imwrite(p,out[frame,:,:,::-1])
        np.save(STAGE/(k+'.rgb.npy'),out)
        np.save(STAGE/(k+'.yuv.npy'),yuv)
        elapsed=time.monotonic()-start
        dump(STAGE/(k+'.json'),dict(job=j,log=log,stats=stats,elapsed_s=elapsed))
        print(k,j['arm'][:2],j['name'],j['regime'],j['n_re'],j['seed_idx'],round(elapsed,2),stats,flush=True)
    return len(items)

def main():
    for d in (JOBS,STAGE,BASE/'errors'): d.mkdir(exist_ok=True)
    os.makedirs('hd_frames_conv',exist_ok=True)
    jobs,_=matrix()
    todo=defaultdict(list)
    for k,j in jobs.items():
        if (JOBS/(k+'.json')).exists() or (STAGE/(k+'.json')).exists(): continue
        a=j['arm']
        if figure(j)!=None: group=(0,j['name'],a)
        elif j['split']=='xiph120' and j['regime'] in phy.AWGN and j['n_re']==1024:
            group=(1,j['name'],CODEC[a],j['regime'] if CODEC[a]=='x265' else '')
        elif j['split']=='davis_test': group=(2,j['name'],CODEC[a])
        elif j['split']=='hd720': group=(4,j['name'],CODEC[a],j['regime'] if CODEC[a]=='x265' else '')
        elif j['n_re']!=1024: group=(5,j['name'],CODEC[a],j['n_re'] if CODEC[a]=='x265' else 0)
        elif j['nr_rx']==4 and j['rx_csi']!='ideal' and j['K1_delay']==1 and not j['eps_n2a']:
            group=(3,j['name'],CODEC[a],j['regime'] if CODEC[a]=='x265' else '')
        else: group=(6,j['name'],CODEC[a],j['regime'],a)
        todo[group].append((k,j))
    def order(g):
        if g[0]==1:
            return (1, {'x264':0,'vvenc':1,'x265':2}[g[2]],g[3],g[1])
        return g
    with ProcessPoolExecutor(24) as pool:
        fs={pool.submit(batch,todo[g]):g for g in sorted(todo,key=order)}
        for f in as_completed(fs):
            try: f.result()
            except Exception:
                print(fs[f],traceback.format_exc(),flush=True)
                (BASE/'errors'/('_'.join(map(str,fs[f]))+'.txt')).write_text(traceback.format_exc())
    print('pool finished',flush=True)
if __name__=='__main__':main()
