"""Offline GPU measurement and counterfactual library for R2-P3."""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for name, suffix in dict(XDG_CACHE_HOME='.cache', HF_HOME='.cache/hf', TMPDIR='.cache',
                         CUDA_CACHE_PATH='.cache/cuda', TORCHINDUCTOR_CACHE_DIR='.cache/inductor').items():
    path = HERE / suffix
    path.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(path)
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4')
# Append the local pure-Python MarkupSafe fallback after the frozen environment.
sys.path.append(str(Path(sys.executable).parents[3] / 'assets/frozen_namespace_v1/VAR_COMM/outputs'
                    '/PRIOR-AWARE-UEP-20261004-V1/ldpc_environment/lib/python3.11/site-packages'))
import numpy as np
import torch
import torch.nn.functional as F
import diffusers
import transformers
from diffusers import DDIMScheduler, UNet2DConditionModel, AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer, Dinov2WithRegistersModel

ROOT = Path('$SEMCOM_DATA_ROOT/external_l1_l2_parallel_verify_20261226/checkpoints')
SD = ROOT / 'sd15_fp16'
PROMPTS = ['a photograph of a bright red double decker bus in a busy London street',
           'underwater photograph of a sea turtle swimming over colorful coral reef',
           'a close up studio portrait photograph of a fluffy white kitten on a black background',
           'a panoramic photograph of snowy mountain peaks above a pine forest at sunrise', '']
HALF = torch.float16
SYNC = torch.cuda.synchronize


def bench(fn):
    for _ in range(20):
        fn()
    SYNC()
    ns = []
    for _ in range(100):
        start = time.perf_counter_ns()
        fn()
        SYNC()
        ns.append(time.perf_counter_ns() - start)
    return dict(median_ms=float(np.median(ns)/1e6), p90_ms=float(np.percentile(ns, 90)/1e6),
                samples_ns=ns)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


@torch.inference_mode()
def measure(out, seeds):
    torch.set_num_threads(4)
    opts = dict(local_files_only=True, torch_dtype=HALF)
    tokenizer = CLIPTokenizer.from_pretrained(SD/'tokenizer', local_files_only=True)
    encoder = CLIPTextModel.from_pretrained(SD/'text_encoder', dtype=HALF, local_files_only=True)
    unet = UNet2DConditionModel.from_pretrained(SD/'unet', **opts)
    vae = AutoencoderKL.from_pretrained(SD/'vae', **opts)
    dino = Dinov2WithRegistersModel.from_pretrained(ROOT/'dinov2_wreg_base', dtype=HALF,
                                                   local_files_only=True)
    sch = DDIMScheduler.from_pretrained(SD/'scheduler', local_files_only=True)
    sch.set_timesteps(8)
    assert not sch.config.clip_sample and sch.config.prediction_type == 'epsilon'
    start = time.monotonic()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '1' and 'A800' in torch.cuda.get_device_name()
    for m in (encoder, unet, vae, dino):
        m.eval().requires_grad_(False).to('cuda')
    info = dict(gpu=torch.cuda.get_device_name(), visible='1', torch=torch.__version__,
                diffusers=diffusers.__version__, transformers=transformers.__version__,
                model_root=str(ROOT), dtype='float16', image_side=512, latent_side=64,
                cfg=7.5, scheduler='DDIM eta=0', timesteps=sch.timesteps.tolist(),
                prompts=PROMPTS, seeds=seeds, warmup=20, timed=100,
                clock='perf_counter_ns, synchronize each iteration', step={})
    def elapsed():
        return round(time.monotonic()-start, 3)

    def encode(prompts):
        tokens = tokenizer(prompts, padding='max_length', max_length=77, truncation=True,
                           return_tensors='pt').input_ids
        return encoder(tokens.to('cuda')).last_hidden_state

    bank = encode(PROMPTS)
    ts = sch.timesteps.cuda()
    # Vectorized DDIM with fp32 schedule arithmetic, fp16 state and UNet.
    alpha = torch.cat((sch.alphas_cumprod[sch.timesteps], sch.final_alpha_cumprod[None])).cuda()
    a, b = alpha.sqrt()[:, None, None, None], (1-alpha).sqrt()[:, None, None, None]

    def step(x, k, action):
        times = ts[k].repeat(2)
        context = torch.cat([bank[4:5].expand(len(x), -1, -1), bank[action]])
        u, c = unet(torch.cat((x, x)), times, encoder_hidden_states=context,
                    return_dict=False)[0].float().chunk(2)
        eps = u + 7.5*(c-u)
        clean = (x.float()-b[k]*eps)/a[k]
        return (a[k+1]*clean+b[k+1]*eps).half(), clean.half()

    def noise(seed, count):
        gen = torch.Generator(device='cuda').manual_seed(seed)
        return torch.randn((count, 4, 64, 64), generator=gen, device='cuda', dtype=HALF)

    def renoise(clean, k, z):
        return (a[k]*clean + b[k]*z).half()

    def decode(x):
        return (vae.decode(x/vae.config.scaling_factor, return_dict=False)[0].float()/2+0.5).clamp(0, 1)

    mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]

    def embed(rgb):
        y = F.interpolate(rgb, size=256, mode='bicubic', align_corners=False, antialias=True)
        y = (y[:, :, 16:240, 16:240].clamp(0, 1)-mean)/std
        return F.normalize(dino(y.half()).last_hidden_state[:, 0].float(), dim=-1)

    probe = noise(seeds[0], 4)
    idx = torch.arange(4, device='cuda')
    for n in range(1, 5):
        x, k, act = probe[:n], idx[:n], idx[:n]
        info['step'][n] = bench(lambda: step(x, k, act))
        print('step', n, info['step'][n]['median_ms'], elapsed(), flush=True)
    info['ratios'] = [s['median_ms']/info['step'][1]['median_ms'] for s in info['step'].values()]
    info['text_bank'] = bench(lambda: encode(PROMPTS))
    info['text_online_cfg'] = bench(lambda: encode(['', PROMPTS[0]]))
    info['text_cached_gather'] = bench(lambda: bank[idx[:1]])
    info['init_noise_pair'] = bench(lambda: noise(seeds[0], 2))
    info['renoise'] = bench(lambda: renoise(probe[:1], idx[:1], probe[1:2]))
    info['decode'] = bench(lambda: decode(probe[:1]))
    rgb = decode(probe[:1])
    info['dino_eval_only'] = bench(lambda: embed(rgb))
    info['profile_s'] = elapsed()
    save(out/'gpu_latency_profile.json', info)
    print('profile', info['ratios'], elapsed(), flush=True)
    cache = out/'cache'
    cache.mkdir(exist_ok=True)
    init = torch.stack([noise(i, 2) for i in seeds])
    N = len(seeds)
    src = init[:, 0]
    eps = init[:, 1]

    def run(x, k, actions):
        ks = torch.full((len(x),), k, device='cuda', dtype=torch.long)
        ids = torch.tensor(actions, device='cuda').repeat(N)
        pairs = [step(xx, kk, aa) for xx, kk, aa in zip(x.split(8), ks.split(8), ids.split(8))]
        return tuple(torch.cat(parts) for parts in zip(*pairs))

    def features(x):
        return torch.cat([embed(decode(part)) for part in x.split(4)])

    # Keeping the same execution microbatch for all states avoids mixing fp16 paths.
    states = [src.repeat_interleave(5, 0)]
    clean = [None]
    for k in range(8):
        nxt, estimate = run(states[-1], k, range(5))
        states.append(nxt)
        clean.append(estimate if k < 7 else nxt)
    latents = torch.stack(states).reshape(9, N, 5, 4, 64, 64)
    target = latents[8, :, :4].flatten(0, 1)
    reference = features(target)
    assert torch.isfinite(reference).all()
    torch.save(dict(states=latents.cpu(), predictions=torch.stack(clean[1:]).reshape(
        8, N, 5, 4, 64, 64).cpu(), dino=reference.reshape(N, 4, -1).cpu(), seeds=seeds),
               cache/'trajectories.pt')
    results = {}

    def score(key, x, offset=0):
        ref = target.view(N, 4, -1)[:, offset:].flatten(0, 1)
        emb = reference.view(N, 4, -1)[:, offset:].flatten(0, 1)
        f = features(x)
        lat = F.cosine_similarity(x.flatten(1).float(), ref.float()).clamp(0, 1)
        sim = (f*emb).sum(1).clamp(0, 1)
        scores = torch.stack([lat, sim], -1).view(N, 4-offset, 2)
        assert torch.isfinite(scores).all(), key
        results[key] = scores.cpu().numpy()

    for depth in range(1, 8):
        score(f'true_{depth}', clean[depth].reshape(N, 5, 4, 64, 64)[:, :4].flatten(0, 1))
    results['true_8'] = np.ones((N, 4, 2), dtype=np.float32)
    results['wrong_final'] = (reference.reshape(N, 4, -1) @ reference.reshape(N, 4, -1).transpose(1,2)).cpu().numpy()
    print('true', elapsed(), flush=True)
    # Direct switches, including cached shallower prefixes. Only score endpoints
    # reachable with the 6, 5, 3 or 2 steps available after packet arrival.
    for kind, branch, offset in [('null', 4, 0), ('switch', 0, 1)]:
        for pre in range(1, 8):
            x = latents[pre, :, branch].repeat_interleave(4-offset, 0)
            stops = {min(8-pre, 12-t) for t in (6, 7, 9, 10) if t >= pre}
            for post in range(1, max(stops)+1):
                x, x0 = run(x, pre+post-1, range(offset, 4))
                if post in stops:
                    score(f'{kind}_{pre}_{post}', x if pre+post == 8 else x0, offset)
            print(kind, pre, elapsed(), flush=True)
        np.savez(cache/'scores.npz', **results)
    # Full grid of eight restart noise levels for the current top-1 prediction.
    for pre in (8, 7, 6):
        base = clean[pre].reshape(N, 5, 4, 64, 64)[:, 0]
        for r in range(1, 9):
            x = renoise(base, 8-r, eps).repeat_interleave(3, 0)
            stops = {min(r, 12-t) for t in (6, 7, 9, 10) if min(t, 8) == pre}
            for post in range(1, max(stops)+1):
                x, x0 = run(x, 8-r+post-1, range(1, 4))
                if post in stops:
                    score(f'edit_{pre}_{r}_{post}', x if post == r else x0, 1)
            print('edit', pre, r, elapsed(), flush=True)
        np.savez(cache/'scores.npz', **results)
    SYNC()
    info.update(gpu_elapsed_s=elapsed(), peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                score_keys=list(results), rollout_unet_B=8, rollout_vae_B=4)
    save(out/'gpu_latency_profile.json', info)


if __name__ == '__main__':
    if sys.argv[1:] == ['dev']:
        measure(HERE, list(range(48)))
    elif sys.argv[1:] == ['confirm'] and os.environ.get('R2_P3_CONFIRM') == 'YES':
        measure(HERE/'confirm', list(range(10000, 10048)))
    else:
        raise SystemExit('Use run_experiment.py --mode dev or the guarded confirm entrypoint')
