"""CPU invariants for the Track C estimators and independent statistical audit."""
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from l1l2_core.channels import cn, equalize
from l1l2_core.models import pack, unpack
import trackC_adardp as track
from trackC_adardp import DOMAINS, matching
from trackC_adardp.channels import CHANNEL_SEEDS, VARIANTS, draw, natural_isosinr, phase_sweep, transmit
from trackC_adardp.datasets import OPEN, openimages512
from trackC_adardp.endpoints import LatentFidelityNet, blend, decode, initial_state
from trackC_adardp.gates import ContextGateUNet, PatchMLP, features, patch_features

spec = spec_from_file_location("audit", Path(__file__).resolve().parents[1] /
                               "experiments/trackC/verify_trackC.py")
audit = module_from_spec(spec)
spec.loader.exec_module(audit)
spec = spec_from_file_location("c1", Path(audit.__file__).with_name("run_c1_context_gates.py"))
runner = module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.fixture(scope="module", autouse=True)
def resources():
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield
    torch.set_num_threads(threads)


class Decoder:
    def decode(self, z, rel, size):
        return F.interpolate(unpack(z, size//8, size//8)[:, :3].sigmoid(), scale_factor=8)


@pytest.fixture
def batch():
    a, b = torch.randn(2, 2, 4, 16, 16)
    return dict(fid=a, gen=b, mu=decode(Decoder(), a), g=decode(Decoder(), b),
                csi=torch.randn(2, 4, 4, 4))


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("policy", [3, 4, 5, 6])
def test_zero_leakage(batch, domain, policy):
    model = ContextGateUNet(domain, policy).eval()
    model.mean.uniform_(0.2,1.2)
    model.std.uniform_(0.1,1.5)
    f = features(batch, domain)
    assert f.shape[1] == 24
    lam = torch.tensor([0.05,0.75])
    mask = {3:slice(20,None), 4:slice(0,20), 5:slice(20,23), 6:slice(0,0)}[policy]
    altered = {k: v.clone() for k,v in batch.items()}
    if policy == 4:
        for k in ("fid","gen","mu","g"):
            altered[k].normal_()
    if policy in (3,5):
        altered["csi"][:, :4 if policy == 3 else 3].normal_(50,10)
    if policy == 6:
        altered["ground_truth"] = torch.rand_like(batch["g"])
    other = features(altered, domain)
    assert (model.standardize(other)[:,mask] == 0).all()
    assert (model(f,lam)-model(other,lam)).abs().max().item() == 0
    assert not torch.equal(model(f,lam),model(f+1,lam))
    size = 128 if domain == DOMAINS[0] else 16
    assert model(f,lam).shape == (2,1,size,size)


def test_capacity_and_fidelity_interface(batch):
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert {count(ContextGateUNet(d,i)) for d in DOMAINS for i in range(3,7)} == {61091}
    assert count(PatchMLP()) == 3506 and patch_features(batch).shape == (2,21,4,4)
    model = LatentFidelityNet()
    assert count(model) == 35188
    assert torch.equal(model(batch["fid"], batch["csi"][:,-1:]), batch["fid"])


@pytest.mark.parametrize("alpha,key", [(0.,"mu"),(1.,"g")])
def test_endpoint_identity(batch, alpha, key):
    for domain in DOMAINS:
        assert torch.equal(blend(Decoder(),batch,domain,alpha),batch[key])
        a = torch.full_like(batch["mu" if domain == DOMAINS[0] else "fid"][:,:1],
                            alpha, requires_grad=True)
        y = blend(Decoder(),batch,domain,a)
        assert torch.equal(y,batch[key])
        y.mean().backward()
        assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0


@pytest.mark.parametrize("db,err", [(0.,-5.),(1.5,-5.),(3.,-5.),(5.,-7.)])
def test_natural(db, err):
    t,c = [natural_isosinr(512,8,998,mean_sinr_db=db,err_db=e) for e in (-28.,err)]
    assert torch.equal(t.sinr,c.sinr) and torch.equal(t.noise_unit,c.noise_unit)
    for link in (t,c):
        assert (link.n0 > 0).all()
        torch.testing.assert_close(link.a.abs().square()/(link.n0+link.err),link.sinr,
                                   rtol=1e-6,atol=0)
        assert abs(link.h.abs().square().mean().item()-1) < .02
        assert link.h.mean().abs() < .02
        assert abs(link.sinr.mean().item()/10**(db/10)-1) < .02
    with pytest.raises(AssertionError):
        natural_isosinr(1,8,10,mean_sinr_db=5,err_db=-5)


def test_surgical():
    t,a,p,c = [draw("surgical_Mechanism",64,8,13,variant=v) for v in VARIANTS]
    for link in (t,a,p):
        assert torch.equal(link.noise_unit,c.noise_unit) and torch.equal(link.sinr,c.sinr)
    for link in (a,p):
        for field in ("a","n0","err"):
            assert torch.equal(getattr(link,field),getattr(c,field))
    assert (a.h*a.a.conj()).angle().abs().max() < 1e-6
    assert (p.h.abs()/p.a.abs()-1).abs().max() < 1e-6
    torch.testing.assert_close(a.h.abs(),c.h.abs(),rtol=1e-6,atol=0)
    assert (p.h*c.h.conj()).angle().abs().max() < 1e-6
    for deg in (0,10,20,35,50):
        z = phase_sweep(deg,64,8,13)
        assert torch.equal(z.noise_unit,c.noise_unit)
        assert (z.h.abs()/c.a.abs()-1).abs().max() < 1e-6
        assert abs((z.h*c.a.conj()).angle().std().rad2deg().item()-deg) < 2


def test_transfer_seed_overlap():
    sizes = dict(calibration=240, fidelity=500, train0=800, train1=800,
                 ofdm_inhomog=150, mixed_iid=150, c2=150)
    ranges = {key: runner.seed_range(key, n) for key,n in sizes.items()}
    audit.verify_seed_ranges(ranges, smoke=False)
    assert ranges["ofdm_inhomog"]["first"] == CHANNEL_SEEDS["ofdm_inhomog"]
    ranges["ofdm_inhomog"].update(first=1004, last=1152)
    with pytest.raises(AssertionError, match="fidelity.*ofdm_inhomog"):
        audit.verify_seed_ranges(ranges, smoke=False)


@pytest.fixture
def isolated_results(tmp_path, monkeypatch):
    for name in ("CACHE", "OUT", "CKPT"):
        monkeypatch.setattr(track, name, tmp_path)
    return tmp_path


@pytest.mark.parametrize("smoke", [False, True])
def test_progress_preserves_completed_run(isolated_results, monkeypatch, smoke):
    peak = iter([900, 300, 100, 200, 150])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: next(peak))
    run = track.Run(smoke)
    final = (run.cache("c1", "json") if smoke else
             isolated_results/"trackC_c1_context_gates_pareto.json")
    interim = run.cache("progress_c1", "json")
    run.finish("c1", {"cells": ["old"]})
    previous = final.read_bytes()
    run = track.Run(smoke)
    run.progress("c1", {"cells": ["partial"]})
    assert final.read_bytes() == previous
    assert json.loads(interim.read_text())["peak_reserved_bytes"] == 300
    resumed = track.Run(smoke)
    resumed.progress("c1", {"cells": ["resumed"]})
    assert final.read_bytes() == previous and json.loads(interim.read_text())["cells"] == ["resumed"]
    resumed.finish("c1", {"cells": ["complete"]})
    assert not interim.exists()
    published = json.loads(final.read_text())
    assert published["cells"] == ["complete"] and published["peak_reserved_bytes"] == 300
    track.Run(smoke).finish("c1", {})
    assert json.loads(final.read_text())["peak_reserved_bytes"] == 150


def test_score_cache_dependencies(isolated_results, monkeypatch):
    run = track.Run(smoke=True)
    key = "example"
    endpoint = run.cache(key+"_endpoints")
    endpoint.write_bytes(b"original")
    run.checkpoint("Pixel_scalar").write_bytes(b"scalar")
    for seed in run.seeds:
        for policy in range(3, 8):
            run.checkpoint(f"Pixel_{seed}_{policy}").write_bytes(b"weights")
    calls = []
    def compute(*args):
        calls.append(1)
        return np.full((2, 2, 9, 2, 6), len(calls), dtype=float)

    monkeypatch.setattr(runner, "stream", lambda data: [data])
    monkeypatch.setattr(runner, "score_batch", compute)
    monkeypatch.setattr(runner, "table", lambda x: {})
    def read():
        values, _ = runner.score(SimpleNamespace(run=run), {"x": range(2)}, key, DOMAINS[0], None)
        return values[0,0,0,0,0]

    def corrupt(path, **fields):
        with np.load(path) as raw:
            data = dict(raw)
        data.update(fields)
        np.savez(path, **data)

    assert read() == read() == 1 and len(calls) == 1
    file = run.cache("example_Pixel_101_0", "npz")
    shard = run.cache("example_Pixel_batch0", "npz")
    # A mislabeled seed/weight must be repaired from the valid batch.
    for metadata in ({"seed": 202}, {"lam": 0.75}, {"fingerprint": "stale"}):
        corrupt(file, values=np.zeros((2,9,6)), **metadata)
        assert read() == 1 and len(calls) == 1
    corrupt(shard, fingerprint="stale")
    file.unlink()
    assert read() == 2
    run.checkpoint("Pixel_101_7").write_bytes(b"changed")
    assert read() == 3
    run.checkpoint("Pixel_scalar").write_bytes(b"changed")
    assert read() == 4
    endpoint.write_bytes(b"new endpoint")
    assert read() == 5
    run.lams = list(reversed(run.lams))
    assert read() == 6
    run.seeds = list(reversed(run.seeds))
    assert read() == 7
    with np.load(run.cache("example_Pixel_average","npz")) as raw:
        assert (raw["values"] == 7).all()


@pytest.mark.parametrize("domain", DOMAINS)
def test_saturated_scores_are_exact_per_image(domain, monkeypatch):
    run = track.Run(True)
    engine = SimpleNamespace(run=run, vae=None, ev=SimpleNamespace(features=lambda x: x[:,0,0]))
    x = torch.zeros(4, 3, 8, 8)
    b = dict(x=x, mu=x+.2, g=x+.8, fid=x, gen=x)
    maps = torch.tensor([0., 1., .5, 1.])[:,None,None,None].expand(4,2,8,8).clone()
    maps[3,:,0,0] = 1-2**-24  # mixed despite float32 mean rounding to one
    def gates(*args):
        for seed in run.seeds:
            yield seed, {m: maps for m in range(2,9)}

    def active_only(vae, src, which, alpha):
        assert not (alpha == 0).flatten(1).all(1).any()
        assert not (alpha == 1).flatten(1).all(1).any()
        return torch.full_like(src[next(iter(src))], .63)

    def fake_metrics(engine, ref, y, features, alpha):
        scores = y.mean((1,2,3))[:,None].repeat(1,6)
        scores[:,-1] = alpha.flatten(1).mean(1)
        return scores

    monkeypatch.setattr(runner, "grid_costs", lambda *args, **kwargs: (None,None))
    monkeypatch.setattr(runner, "gate_maps", gates)
    monkeypatch.setattr(runner, "blend", active_only)
    monkeypatch.setattr(runner, "metrics", fake_metrics)
    scores = runner.score_batch(engine, b, domain, None)
    for s in scores:
        for j in range(len(run.lams)):
            audit.verify_endpoints(s[:,:,j])
    assert (scores[:,0,2:,:,-1] == 0).all() and (scores[:,1,2:,:,-1] == 1).all()
    assert (scores[:,2:,2:,:,-1] < 1).all()
    scores[0,1,7,0,0] += 1e-14
    with pytest.raises(AssertionError):
        audit.verify_endpoints(scores[0,:,:,0])


def test_phase_replay_rejects_tampering():
    # Six images exercise a full draw and a short tail on the same RNG device.
    source = pack(torch.randn(6,4,32,32))
    draws = [transmit(source[i:i+4], 1., 10000+i, "phase_sweep", deg=50)
             for i in range(0, len(source), 4)]
    links = [row[4] for row in draws]
    raw = {key: torch.cat([getattr(link,key) for link in links]).numpy()
           for key in ("sinr", "err", "n0")}
    raw["diag"] = torch.cat([row[5] for row in draws]).numpy()
    raw["gain"] = torch.cat([link.a.abs().square() for link in links]).numpy()
    phase = torch.cat([(link.h*link.a.conj()).angle() for link in links]).numpy()

    def replay(deg):
        audit.verify_draw(raw, "phase_sweep", 10000, "cpu", deg=deg, phase=phase, source=source)

    replay(50)
    for wrong in (0, 20):
        with pytest.raises(AssertionError):
            replay(wrong)
    for field in (0, 2):
        old = raw["diag"][-1,field]
        raw["diag"][-1,field] = 0
        with pytest.raises(AssertionError):
            replay(50)
        raw["diag"][-1,field] = old


@pytest.mark.parametrize("side", [8,16])
def test_blocks_and_bridge(side):
    shape = (4,side,side,1)
    link = draw("ofdm_inhomog",4,side,2)
    for region, low, high in [(link.n0>0.3,.25,.3), (link.err>.1,.25,.3),
                              ((link.n0<=0.3)&(link.err<=.1),.4,.5)]:
        prop = region.float().flatten(1).mean(1)
        assert (prop>=low).all() and (prop<=high).all()
    z = pack(torch.randn(4,4,side*4,side*4))
    w,obs,var,csi,_,_ = transmit(z,1.35,19,"mixed_iid")
    gen = torch.Generator().manual_seed(19)
    a = cn(shape,"cpu",gen)
    n = 10**(-torch.empty(shape).uniform_(1,20,generator=gen)/10)
    e = 10**(torch.empty(shape).uniform_(-25,-4,generator=gen)/10)
    a *= (1-e).sqrt()
    u = z.view(4,side,4,side,4,2).transpose(2,3).reshape(4,side,side,32)
    u = u/z.abs().square().mean(1).sqrt()[:,None,None,None]
    y = (a+cn(shape,"cpu",gen)*e.sqrt())*u+cn(u.shape,"cpu",gen)*n.sqrt()
    expected = equalize(y,a,n,e)[0].view(4,side,side,4,4,2).transpose(2,3).reshape(4,-1)
    torch.testing.assert_close(pack(w),expected*1.35,rtol=0,atol=0)
    alpha = 1/(1+2*var/1.35**2)
    torch.testing.assert_close(w,obs*alpha,atol=1e-6,rtol=1e-5)
    assert csi.shape == (4,4,side,side)


def test_noise_matching():
    a = torch.tensor([0.2,0.9])
    at = torch.tensor([0.5])
    z,eps,innovation = torch.randn(3,100000,2)
    obs = z + ((1-a)/a).sqrt()*eps
    state = initial_state(obs*a,obs,a,at,innovation)
    assert torch.equal(state[:,0],(obs*a.sqrt())[:,0])
    assert abs((state[:,1]-at.sqrt()*z[:,1]).var().item()-0.5)<.01
    # A measured prior below one changes the added noise in SD units.
    variance = .63 * (1-a)/a
    obs = z * .63**.5 + variance.sqrt()*eps
    state = initial_state(obs*a,obs,a,at,innovation,variance)
    assert abs((state[:,1]-(at*.63).sqrt()*z[:,1]).var().item()-0.5)<.01


def test_openimages(tmp_path):
    Image.new("L", (600,600)).save(tmp_path/"gray.jpg")
    Image.new("RGB", (511,700)).save(tmp_path/"small.jpg")
    (tmp_path/"broken.jpg").write_bytes(b"invalid")
    expected = {}
    for name, w, h, color in (("wide", 768, 512, "red"), ("tall", 560, 720, "green"),
                              ("square", 512, 512, "blue")):
        path = tmp_path/f"{name}.jpg"
        image = Image.new("RGB", (w,h), "white")
        side = min(w,h)
        x, y = (w-side)//2, (h-side)//2
        image.paste(color, (x,y,x+side,y+side))
        image.paste("black", (x+16,y+32,x+57,y+101))
        image.save(path)
        with Image.open(path) as decoded:
            crop = decoded.crop((x,y,x+side,y+side)).resize((512,512), Image.Resampling.BICUBIC)
            expected[path.name] = torch.from_numpy(np.array(crop)).permute(2,0,1).float()/255
    files = sorted(tmp_path.glob("*.jpg"))
    order = np.random.default_rng(20261227).permutation(len(files))
    images, names = openimages512(count=3, root=tmp_path)
    assert names == [files[i].name for i in order if files[i].name in expected]
    assert torch.equal(images, torch.stack([expected[name] for name in names]))
    again, ids = openimages512(count=3, root=tmp_path)
    assert names == ids and torch.equal(images, again)
    with pytest.raises(ValueError, match="Only 3 eligible"):
        openimages512(count=4, root=tmp_path)
    with pytest.raises(ValueError, match="positive"):
        openimages512(count=0, root=tmp_path)


@pytest.mark.skipif(not OPEN.exists(), reason="local OpenImages mirror absent")
def test_openimages_mirror():
    x, ids = openimages512()
    assert x.shape == (60,3,512,512) and x.dtype == torch.float32 and x.device.type=="cpu"
    assert 0 <= x.min() and x.max() <= 1
    assert len(set(ids)) == 60


@pytest.mark.parametrize("groups",[1,2])
def test_front(groups):
    rng = np.random.default_rng(42)
    x,y = rng.random((2,100,7*groups,9)).round(2)
    x[:,5:7] -= 1
    a,b,c = matching.front(x,y,groups)
    u,v,w = audit.front(x,y,groups)
    assert np.max(abs(a-u)) < 1e-12 and np.max(abs(b-v)) < 1e-12 and np.array_equal(c,w)
    if groups == 1:
        assert np.array_equal(b,matching.front(x[:,:5],y[:,:5])[1])


def test_three_seed_tables():
    rng = np.random.default_rng(917)
    scores = rng.uniform(size=(3,24,9,7,6)).astype("float32").astype(float)
    scores[:,:,:2] = scores[:1,:,:2,:1]
    vals = matching.draws(scores)
    audit.check(vals[4:],audit.bootstrap(scores.sum(0))/3)
    report = matching.table(scores)
    audit.verify_front(report,[vals],3)
    audit.verify_stat(report["rows"],vals,3)
