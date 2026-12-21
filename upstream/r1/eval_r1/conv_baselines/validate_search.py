"""Why a local bracket cannot replace the frozen bisection in general."""
from std_arms_r1 import co,ds,fast_fit,OLLAR1
from suites import BASE
def main():
    f=ds.frames('xiph120','foreman')[8]
    e=co.Encoder('x264')
    sizes={q:len(e.trial(f,q,.25).packet) for q in (45,46,47)}
    assert sizes[45]<sizes[46] and sizes[47]<=sizes[45]
    a=e.fit(f,sizes[45],scales=(.25,))
    b=fast_fit(e,f,sizes[45],47,scales=(.25,))
    assert a.packet==b.packet and a.qp==b.qp==45
    c=OLLAR1()
    c.update(False)
    for _ in range(19): c.update(True)
    assert abs(c.offset)<1e-12
    for _ in range(60): c.update(False)
    assert c.offset==-12
    for _ in range(600): c.update(True)
    assert c.offset==1
    ds.dump(BASE/'counterexample.json',dict(clip='foreman',frame=8,scale=.25,codec='x264',
            packet_bytes=sizes,capacity=sizes[45],local_bracket=[46,47],reference_qp=a.qp,
            warm_qp=b.qp,ack_nack_balance=True,clipping=True))
if __name__=='__main__': main()
