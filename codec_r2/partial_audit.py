"""Exercise the trained decoder under recurrent erasures in both directions."""
import torch
from frozen import load, endpoint, dump, rgb2ycbcr
from s2_plh_codec_r2 import S2PLHCodec, same
from cross_hardware_audit import precision, db


@torch.inference_mode()
def run():
    g = endpoint('cuda')
    a, b = endpoint('cpu'), endpoint('cpu')
    gpu = S2PLHCodec(nets=g, cpu_nets=a, native_display=True)
    cpu = S2PLHCodec(nets=b, cpu_nets=b)
    rows = []
    for j, (name, rgb) in enumerate(load('cal')):
        src = rgb2ycbcr(rgb)
        for tx, rx in ((gpu, cpu), (cpu, gpu)):
            u = v = None
            for t, x in enumerate(src.split(1)):
                cut = (j % 3 + 1) if t == 0 else 1
                drop = (t % 2 == 0)
                precision('tf32')
                pk, full = tx.encode(x.to(tx.device), u, 32, cut, salt=t % 4)
                u = tx.decode(pk[0], None, u) if drop else full
                v = rx.decode(pk[0], None if drop else pk[1], v)
                assert same(u, v)
                rows.append(
                    dict(name=name, t=t, tx=tx.device.type, cut=cut, dropped=drop, exact=True,
                         bytes=len(pk[0]) + (0 if drop else len(pk[1])),
                         db=db(v.frame, (rgb[t:t + 1].cpu() * 255).round())))
        print(name, len(rows), flush=True)
    dump(
        'partial_r2.json',
        dict(qp=32, frames=len(rows), partial=sum(r['dropped'] for r in rows),
             exact=sum(r['exact'] for r in rows), rows=rows))


if __name__ == '__main__':
    run()
