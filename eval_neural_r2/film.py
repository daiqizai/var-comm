from wireless import *
from std_arms_r1 import run_link,ARMS as BASELINES
from collections import OrderedDict
from PIL import Image,ImageDraw,ImageFont
def select(peaks,rescue):
    # No quality metric is used. The supplemental example conditions on a rescue.
    choices=[]
    for name in ds.names(H):
        for i in range(3):
            j=Job(H,name,M,B,peaks[H+'/'+B],i)
            rows=j.read()['rows']
            other=j._replace(arm=S,peak=8192).read()['rows'] if rescue else None
            for t in range(1,45):
                w=rows[t-1:t+4]
                if w[0]['outcome']=='H' or w[1]['outcome']!='H' or w[-1]['outcome']=='H':continue
                if w[1]['shadow']<=0 or w[-1]['shadow']>0:continue
                if rescue and not (other[t]['rescue'] and other[t]['outcome']=='B' and other[t+3]['outcome']=='F'):continue
                choices.append((sum(r['outcome']=='H' for r in w),w[1]['shadow'],j,t-1))
    return max(choices,key=lambda q:q[:2])[2:]
def film(rescue=False):
    peaks=json.loads((D/'matches.json').read_text())['peaks']
    j,start=select(peaks,rescue)
    js=j._replace(arm=S,peak=8192)
    _,n,_,r,_,i,*_=j
    print('selected',j,start,flush=True)
    src=ds.frames(H,n)
    b3=BASELINES[2]
    conv=dict(split=H,name=n,arm=b3,regime=r,seed_idx=i,n_re=8192,nr_rx=4,rx_csi='pilot_lmmse',K1_delay=1,eps_n2a=0.,eps_a2n=0.)
    ch=trace(H,n,r,8192,i,None,1,4)
    log,out,_,_=run_link(conv,src[:start+5],ch[:start+5],OrderedDict())
    for row in log:
        assert row['bytes']<=row['capacity'] and row['charged_re']<=8192
    dest=HERE/'filmstrip_hd720'
    if rescue:dest=dest/'rv2'
    dest.mkdir(exist_ok=True)
    frames={'Ground_Truth':src,b3:out}
    logs={b3:log}
    for job in (j,js):
        d,rec=run(job,frames=True)
        ref=job.read()['rows']
        for a,b in zip(d['rows'],ref):
            for key in ('t','key','mode','outcome','charged','psnr','status'):assert a[key]==b[key],(key,a,b)
        frames[job.arm]=rec
        logs[job.arm]=ref
    ts=list(range(start,start+5))
    # Most moving 320 x 240 source region on a 32-pixel grid.
    m=np.abs(np.diff(src[ts].astype('float32'),axis=0)).mean((0,3))
    _,x,y=max((float(m[y:y+240,x:x+320].mean()),x,y) for x in range(0,961,32) for y in range(0,481,32))
    crop=(x,y,x+320,y+240)
    manifest=dict(suite=H,clip=n,seed=i,regime=r,frames=ts,peak={S:8192,M:j.peak,b3:8192},
        selection='Among five-frame windows starting before a new A3_Matched freeze under blockage and ending with reception outside blockage, maximize held slots then initial attenuation. Crop maximizes temporal absolute change in source RGB on a 32 pixel grid.',
        crop_xyxy=crop,rows={a:[v[t] for t in ts] for a,v in logs.items()},files=[])
    if rescue:manifest['selection']+=' This supplemental example also requires S2 base rescue on the first held slot and full reception on the last slot.'
    else:manifest['supplemental']='rv2/manifest.json'
    for cropped in (False,True):
        w,h=(320,240) if cropped else (1280,720)
        header=52
        grid=Image.new('RGB',(5*w,4*(h+header)),'#101820')
        draw=ImageDraw.Draw(grid)
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17 if cropped else 30)
        for row,(a,pix) in enumerate(frames.items()):
            for col,t in enumerate(ts):
                im=Image.fromarray(pix[t])
                if cropped:im=im.crop(crop)
                name=f'{a}_t{t:02d}'+('_crop' if cropped else '')+'.png'
                im.save(dest/name)
                assert np.array_equal(np.asarray(Image.open(dest/name)),np.asarray(im))
                manifest['files'].append(name)
                xx,yy=col*w,row*(h+header)
                grid.paste(im,(xx,yy+header))
                label={'Ground_Truth':'Ground Truth',b3:'B3 H.265 + RPS'}.get(a,a)
                flag=''
                if a in logs:
                    status=logs[a][t]['outcome']
                    flag='Hold' if status.startswith('hold') or status=='H' else 'Base' if status=='B' else 'Full'
                draw.text((xx+8,yy+11),f'{label}   t={t}   {flag}',font=font,fill='#ffbd71' if flag=='Hold' else '#e5f6ff')
        fn='crops.png' if cropped else 'filmstrip.png'
        grid.save(dest/fn)
        manifest['files'].append(fn)
    dump(dest/'manifest.json',manifest)
if __name__=='__main__':
    film()
    film(True)
