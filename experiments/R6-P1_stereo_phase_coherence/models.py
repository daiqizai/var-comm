import guard
import time
import json
from contextlib import contextmanager
import torch
from torchvision.models.optical_flow import raft_small
from diffusers import AutoencoderKL
import lpips

torch.manual_seed(61)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_grad_enabled(False)


def history():
    p = guard.OUT/'gpu_runtime.json'
    return json.loads(p.read_text()) if p.exists() else dict(seconds=0, runs=[], device=2)


def check():
    if time.perf_counter() > deadline:
        raise TimeoutError('GPU wall clock limit')


@contextmanager
def gpu(label):
    global deadline
    log = history()
    start = time.perf_counter()
    deadline = start + 710 - log['seconds']
    check()
    torch.cuda.set_per_process_memory_fraction(2700 * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    run = dict(stage=label, ok=False)
    try:
        yield run
        torch.cuda.synchronize()
        run['ok'] = True
    finally:
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        run.update(seconds=elapsed, peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                   peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
        log['runs'].append(run)
        log['seconds'] += elapsed
        guard.dump('gpu_runtime.json', log)
        print(run, flush=True)


class Models:
    def __init__(self):
        self.raft = raft_small(weights=None)
        self.raft.load_state_dict(torch.load(guard.BASE/'analysis/dir2_delivery_beyond_prefix_20261207/models/raft_small_C_T_V2-01064c6d.pth', map_location='cpu', weights_only=True))
        self.vae = AutoencoderKL.from_pretrained(str(guard.BASE/'external_l1_l2_parallel_verify_20261226/checkpoints/sd15_fp16/vae'), local_files_only=True, torch_dtype=torch.float16)
        self.lp = lpips.LPIPS(net='alex',verbose=False)
        for model in (self.vae,self.lp,self.raft):
            model.eval().requires_grad_(False)

    def cuda(self):
        for model in (self.vae,self.lp,self.raft):
            model.to('cuda',memory_format=torch.channels_last)
        return self

    def encode(self, x):
        return self.vae.encode((2*x-1).to(self.vae.dtype, memory_format=torch.channels_last)).latent_dist.mean

    def decode(self, z):
        return (self.vae.decode(z.to(self.vae.dtype,memory_format=torch.channels_last)).sample.float()*.5+.5).clamp(0,1)

    def flow(self, l, r):
        with torch.autocast('cuda'):
            return -self.raft(2*l-1,2*r-1)[-1][:,0].float()

    def percept(self, x, ref):
        return self.lp(2*x-1,2*ref-1).flatten()


if __name__ == '__main__':
    m = Models()
    with gpu('pilot') as run:
        m.cuda()
        x = torch.rand(64,3,128,128,device='cuda')
        y = torch.rand(8,3,192,192,device='cuda')
        for name, fn in [('raft64',lambda:m.flow(x,x.flip(-1))),('vae8',lambda:m.decode(m.encode(y))),
                         ('lp64',lambda:m.percept(x,x.flip(-1))),('decode16',lambda:m.decode(x[:16,:1,:16,:16].expand(-1,4,-1,-1)))]:
            out = fn()
            assert out.isfinite().all()
            t = time.perf_counter()
            for i in range(12):
                fn()
            torch.cuda.synchronize()
            run[name] = (time.perf_counter()-t)/12
            print(name,run[name],torch.cuda.max_memory_reserved()/2**20,flush=True)
