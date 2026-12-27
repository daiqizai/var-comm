"""Lazy, reproducible wire images. No question is given to an encoder."""
from pathlib import Path
from multiprocessing import Pool

from codec import BUDGETS, indexed, perceive, prior, receive, webp
from vision import arguments, digest, inputs, original, save

CODEC = digest(Path(__file__).with_name('codec.py').read_bytes())[:16]


class Sender:
    def __init__(self, args, row):
        self.cache = args.out_dir/'cache'
        self.src = original(args.png_root, row)
        self.clean = perceive(self.cache, self.src)
        self.order = prior(self.src, self.clean)
        self.prefix = CODEC + '-' + row['png_sha256']
        self.states = {}

    def send(self, cap, tile=None):
        if (cap,tile) not in self.states:
            path = self.cache / f'{self.prefix}-{cap}-{tile}.wire'
            if path.exists():
                wire = path.read_bytes()
            else:
                wire = webp(self.src,cap) if tile is None else indexed(self.src,tile,cap)
                if len(wire)>cap:
                    raise ValueError('Packet overflow')
                tmp = path.with_suffix('.partial')
                tmp.write_bytes(wire)
                tmp.replace(path)
            self.states[cap,tile] = wire, receive(self.cache,wire,tile is not None)
        return self.states[cap,tile]


def warm(job):
    args,row = job
    tx = Sender(args,row)
    for cap in BUDGETS:
        tx.send(cap)
        tx.send(2*cap)
        for tile in tx.order[:2]:
            tx.send(cap,tile)


if __name__ == '__main__':
    args = arguments()
    groups = [g for g in inputs(args.manifest) if g[0]['role']=='dev_cal']
    with Pool(args.workers) as pool:
        for n,_ in enumerate(pool.imap_unordered(warm, ((args,g[0]) for g in groups)),1):
            if n%20==0 or n==len(groups):
                print(n,'cal charts cached',flush=True)
