"""TX-only adaptation on cal, error-free transport, constant delayed CSI."""
from dataclasses import asdict
from neural_r1.fbl_controller import FBLProgressiveController
from neural_r1.frozen import dump, load
from neural_r1.s2_plh_codec import S2PLHCodec, TransceiverSession, pad_tb, same


def run():
    rows = []
    codec = S2PLHCodec()
    for name, rgb in load('cal'):
        codec.alpha_R.clear()
        session = TransceiverSession(codec)
        ctrl = FBLProgressiveController()
        for t, v in enumerate(rgb.split(1)):
            ctrl.observe(9.)
            a, pk, full, base, info = session.plan(ctrl, v, len(rgb) - 1 - t, n_pilot=16)
            blocks = [pad_tb(p, cap) for p, cap in zip(pk, a.caps)]
            status = session.receive(blocks[0], blocks[1] if a.cut else None, full, v)
            assert status in ('base', 'full') and same(session.rx, full)
            ctrl.feedback(a, True)
            session.feedback(True, full, base)
            rows.append(
                dict(clip=name,
                     t=t,
                     action=asdict(a),
                     fit=info,
                     bytes=list(map(len, pk)),
                     event=session.tracker.events[-1]))
        print(name, flush=True)
    dump(
        'canary_r1.json',
        dict(delayed_db=9,
             protocol='error-free transport, constant observation, 16 pilots, 1008 data REs',
             rows=rows))


if __name__ == '__main__':
    run()
