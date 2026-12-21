"""Warm, synchronized latency measurements and cross-device causality probes."""
import time
import numpy as np
import torch
from frozen import endpoint, load, dump, rgb2ycbcr, round_and_to_int8
from s2_plh_codec_r2 import S2PLHCodec, RefFrame, checkpoint, same, quant, Header
from lca_model import ProgressiveLatticeAdapter


def bench(fn, n=30):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(n):
        t = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter_ns() - t) * 1e-6)
    return dict(n=n, mean_ms=np.mean(values), median_ms=np.median(values),
                p95_ms=np.percentile(values, 95))


def prior(c, ref, y, z, q):
    if ref is None:
        i = c.i
        par = i.y_prior_fusion(i.hyper_dec(z))
        vals = i.compress_prior_4x(y, par, i.y_spatial_prior_reduction, i.y_spatial_prior_adaptor_1,
                                   i.y_spatial_prior_adaptor_2, i.y_spatial_prior_adaptor_3,
                                   i.y_spatial_prior)
        syms = [i.gaussian_encoder.build_indexes_encoder(a, b) for a, b in zip(vals[:4], vals[4:8])]
        return vals[-1], None, syms
    p = c.p
    ctx, ct = c.context(ref, c.size)
    par = p.res_prior_param_decoder(z, ct * p.q_feature[q:q + 1])
    a, b, s, r, full = p.compress_prior_2x(y, par, p.y_spatial_prior)
    return full, ctx, [
        p.gaussian_encoder.build_indexes_encoder(a, s),
        p.gaussian_encoder.build_indexes_encoder(b, r)
    ]


class PlainCPU(S2PLHCodec):

    def layout(self, x):
        return x.to(self.prior_device).contiguous()


@torch.inference_mode()
def run():
    torch.set_flush_denormal(True)
    gpu = endpoint('cuda')
    cpu = endpoint('cpu')
    native = S2PLHCodec(nets=gpu, canonical_prior=False)
    canon = S2PLHCodec(nets=gpu, cpu_nets=cpu)
    plain = PlainCPU(nets=gpu, cpu_nets=endpoint('cpu', channels_last=False))
    x = rgb2ycbcr(next(load('cal'))[1])
    q = 32
    _, anchor = canon.encode(x[:1], None, q)
    _, parent = canon.encode(x[1:2], anchor, q)
    rows = []
    for kind, ref, t in (('I', None, 0), ('P', parent, 2)):
        src = x[t:t + 1]
        if ref is None:
            y = gpu[0].enc(src, gpu[0].q_scale_enc[q:q + 1])
            z = round_and_to_int8(gpu[0].hyper_enc(y))[0]
        else:
            ctx, _ = native.context(ref, native.size)
            y = gpu[1].encoder(src, ctx, gpu[1].q_encoder[q:q + 1])
            z = round_and_to_int8(gpu[1].hyper_encoder(y))[0]
        host_y, host_z = y.cpu(), z.cpu()
        for label, c in [('native_fp32', native), ('cpu_nchw', plain),
                         ('cpu_channels_last', canon)]:
            v, w = (y, z) if c is native else (host_y, host_z)
            cost = bench(lambda: prior(c, ref, v, w, q))
            packets, u = c.encode(src, ref, q, 1)
            assert same(u, c.decode(*packets, ref))
            h = Header.read(packets[0])
            full, ctx, syms = prior(c, ref, v, w, q)
            record = dict(kind=kind, profile=label, prior=cost,
                          encode=bench(lambda: c.encode(src, ref, q, 1)),
                          decode=bench(lambda: c.decode(*packets, ref)))
            if c is canon:
                # Even identical decoded latents and context do not guarantee identical Q4.12 states.
                f = native.recon(h, full.cuda(), None if ctx is None else ctx.cuda())
                record['native_synthesis_diff_q412'] = dict(
                    frame=int((f.frame != u.frame).sum()), feature=int(
                        (f.feature != u.feature).sum()) if f.feature is not None else 0)
                record['native_index_differences'] = {}
                for tf in [False, True]:
                    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = tf
                    _, _, local = prior(native, ref, y, z, q)
                    record['native_index_differences']['tf32' if tf else 'fp32'] = [
                        int(((a.cpu() & 255) != (b & 255)).sum()) for a, b in zip(local, syms)
                    ]
                torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
            if c is not plain:
                for use in [False, True]:
                    c.use_lca = use
                    record['base_lca' if use else 'base_map'] = bench(
                        lambda: c.decode(packets[0], None, ref))
            rows.append(record)
            print(record, flush=True)
    crc = bench(lambda: RefFrame(parent.feature, parent.frame, parent.seq).tag(2))
    net = ProgressiveLatticeAdapter()
    dump(
        'timing_r2.json',
        dict(
            threads=torch.get_num_threads(), torch=str(torch.__version__), method=
            'First DAVIS cal clip, 256x256 QP32. 4 warmups then synchronized wall time, batch one. Prior includes context, hyper synthesis, masked quantization and CDF index generation. Excludes analysis, transfers of y/z, rANS and reconstruction. End-to-end times use a cached parent tag. CRC timing uses a fresh GPU parent.',
            crc=crc, parameters={
                k: sum(p.numel() for p in v.parameters())
                for k, v in net.named_children()
            }, rows=rows))


if __name__ == '__main__':
    run()
