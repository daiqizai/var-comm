"""Local report plot. No network, external data, or packages beyond the frozen runtime."""
import seal
import os,csv,ctypes as c,math
os.environ['XDG_CACHE_HOME']=os.path.abspath('.cache')
lib=c.CDLL('libcairo.so.2')
D,I,S,P=c.c_double,c.c_int,c.c_char_p,c.c_void_p
def func(name,ret,*args):
    f=getattr(lib,'cairo_'+name); f.restype=ret; f.argtypes=args
    return f
W,H=1320,650
surface=func('image_surface_create',P,I,I,I)(0,W,H)
ctx=func('create',P,P)(surface)
def call(name,*types):
    f=func(name,None,P,*types)
    return lambda *a:f(ctx,*a)
rgb=call('set_source_rgb',D,D,D)
def color(h):rgb(*(int(h[i:i+2],16)/255 for i in (0,2,4)))
move=call('move_to',D,D); to=call('line_to',D,D); width=call('set_line_width',D)
stroke=call('stroke'); fill=call('fill')
def line(x,y,x2,y2,h,w=1,dash=0):
    color(h); width(w)
    func('set_dash',None,P,c.POINTER(D),I,D)(ctx,(D*2)(dash,dash),2 if dash else 0,0)
    move(x,y); to(x2,y2); stroke()
def text(x,y,s,size=18,h='223448',bold=0,center=0):
    call('select_font_face',S,I,I)(b'DejaVu Sans',0,bold)
    call('set_font_size',D)(size)
    z=s.encode(); ext=(D*6)()
    call('text_extents',S,c.POINTER(D))(z,ext)
    start=x-center*ext[4]
    assert 0<start and start+ext[4]<W,(s,start,ext[4])
    color(h); move(start,y); call('show_text',S)(z)
blue='006893'; rust='AC410A'
def point(x,y,h):
    color(h)
    if h==blue:call('arc',D,D,D,D,D)(x,y,5,0,math.tau)
    else: call('rectangle',D,D,D,D)(x-5,y-5,10,10)
    fill()
color('FFFFFF');call('paint')()
text(36,46,'What does the extra forward bit buy?',31,bold=1)
text(36,79,'Adaptive utility minus the blind comparator  ·  2/4 bits  ·  equal weights  ·  exact match',20)
for x,label,h,dash in [(41,'Same rate',blue,0),(251,'Blind +1 bit',rust,6),(486,'G2 target  +0.03','526477',3)]:
    line(x,118,x+52,118,h,2.8,dash)
    if h in (blue,rust): point(x+26,118,h)
    text(x+64,124,label,18,h,bold=1)
text(1268,124,'Whiskers show paired 95% CIs',17,center=1)
with open('rho_sweep.csv') as f: data=list(csv.DictReader(f))
def Y(v):return 177+(.13-v)*1400
for start,tag,title in [(92,'chartqa','ChartQA  ·  873 tables'),(735,'celeba','CelebA  ·  2,451 profiles')]:
    text(start,166,title,21,bold=1)
    rows=[r for r in data if r['task']==tag and r['loss']=='exact' and r['b1']=='2' and r['b2']=='4' and float(r['wB'])==1]
    assert len(rows)==7
    def X(r):return start+float(r['rho'])*540
    for v in [-.1,-.05,0,.05,.1,.03]:
        y=Y(v)
        line(start,y,start+540,y,'526477' if v in (0,.03) else 'D7DFE7',1.6 if v in (0,.03) else 1,3 if v==.03 else 0)
        if v!=.03:text(start-12,y+6,f'{v:+.2f}' if v else '0',17,center=1)
    for r in rows: text(X(r),587,r['rho'],16,center=.5)
    for key,h,dash in [('G_same',blue,0),('G_switch',rust,6)]:
        for r,s in zip(rows,rows[1:]):
            line(X(r),Y(float(r[key])),X(s),Y(float(s[key])),h,3,dash)
        for r in rows:
            x=X(r)
            lo,hi=Y(float(r[key+'_lo'])),Y(float(r[key+'_hi']))
            assert 173<hi<=lo<565
            line(x,lo,x,hi,h,2)
            for y in (lo,hi):line(x-6,y,x+6,y,h,2)
            point(x,Y(float(r[key])),h)
text(W/2,628,'Persistence  ρ   ·   probability of repeating the previous horizon',20,center=.5)
WRITE=c.CFUNCTYPE(I,P,P,c.c_uint)
with open('predictability.png','wb') as out:
    @WRITE
    def callback(_,p,n):
        out.write(c.string_at(p,n)); return 0
    assert func('surface_write_to_png_stream',I,P,WRITE,P)(surface,callback,None)==0
func('destroy',None,P)(ctx); func('surface_destroy',None,P)(surface)
