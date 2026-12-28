"""Matched binary scenes. Only the central panel depends on the fact."""
import hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

facts=[('red STOP sign','green GO sign'),('speed limit 30','speed limit 60'),
       ('left arrow','right arrow'),('OPEN shop sign','CLOSED shop sign'),
       ('yellow star','blue circle'),('sun in blue sky','crescent moon at night')]
def render(seed,f,return_box=False):
    r=np.random.default_rng(seed)
    d=seed%6
    im=Image.new('RGB',(256,256),tuple(map(int,r.integers(110,230,3))))
    g=ImageDraw.Draw(im)
    for i in range(18):
        x,y=r.integers(0,250,2)
        g.rectangle((x,y,x+int(r.integers(4,23)),y+15),fill=tuple(map(int,r.integers(50,225,3))))
    x,y=r.integers(107,150,2)
    font=r.choice(['Sans','Serif','SansMono'])
    box=(x-99,y-81,x+99,y+81)
    bg=[['#ba1010','#007e32'],['white']*2,['#163364']*2,['black']*2,['#342e46']*2,['#49aeff','#101339']][d][f]
    g.rounded_rectangle(box,18,bg,'white',5)
    if d in (0,1,3):
        word=[['STOP','GO'],['30','60'],[],['OPEN','CLOSED']][d][f]
        size=[50,94,0,32][d]
        face=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVu'+font+'-Bold.ttf',size)
        g.text((x,y),word,'black' if d==1 else 'white',font=face,anchor='mm')
    elif d==2:
        g.polygon([(x+(2*f-1)*u,y+v) for u,v in [(-73,-20),(0,-20),(0,-60),(75,0),(0,60),(0,20),(-73,20)]],'white')
    elif d==4 and not f:
        for i in range(5):
            ang=i*2*np.pi/5-np.pi/2
            if i==0: pts=[]
            for a,b in [(ang,72),(ang+np.pi/5,31)]: pts.append((int(x+b*np.cos(a)),int(y+b*np.sin(a))))
        g.rectangle((x-74,y-74,x+74,y+74),bg)
        g.polygon(pts,'yellow')
    else:
        g.ellipse((x-54,y-54,x+54,y+54),('#268cff' if d==4 else ('white' if f else 'yellow')))
        if d==5 and f: g.ellipse((x-26,y-66,x+76,y+36),bg)
    if return_box: return np.asarray(im), box
    return np.asarray(im)


def check_scenes(seeds):
    seen=set()
    pair_changes=[]
    for seed in seeds:
        first, box=render(seed,0,True)
        second, other=render(seed,1,True)
        assert box==other
        diff=(first!=second).any(axis=-1)
        x0,y0,x1,y1=box
        pair_changes.append(int(diff.sum()))
        diff[y0:y1+1,x0:x1+1]=False
        assert not diff.any()
        for image in [first,second]:
            seen.add(hashlib.sha256(image.tobytes()).hexdigest())
    assert min(pair_changes)>0 and len(seen)==2*len(seeds)
    return dict(unique_images=len(seen),changed_pixels_outside_panel=0,
                min_pixels_changed=min(pair_changes),max_pixels_changed=max(pair_changes))
