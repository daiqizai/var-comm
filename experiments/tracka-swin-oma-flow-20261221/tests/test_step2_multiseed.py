"""CPU tests for the Step-2 statistical and physical protocol."""
from pathlib import Path
import sys
import numpy as np
from scipy import stats
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import step2_report as report
from step2_report import suite, ev, ch, v


def test_matrix_and_isolation():
    left, right = (set(suite.jobs(i)) for i in (0, 1))
    assert left.isdisjoint(right)
    assert left | right == {(t, i) for t in suite.ARMS for i in range(3)}
    for shard in (0, 1):
        jobs = suite.jobs(shard)
        for j, (tag, i) in enumerate(jobs):
            if tag in suite.BASE:
                assert (suite.BASE[tag], i) in jobs[:j]
    grid = set(ev.cells())
    assert len(grid) == len({cell.path for cell in ev.cells()}) == len(list(ev.cells()))
    for ds in ch.DRAWS:
        for c in ch.CORE:
            for tag in suite.ARMS:
                for i in range(3):
                    assert ev.Cell(ds, c, tag, i) in grid
    assert ch.DRAWS[ch.EXT] == ch.DRAWS[ch.COCO] == [8201, 8202, 8203]


def test_bca_student_holm():
    x = np.random.default_rng(382).exponential(size=24)
    (lo, hi, lower, upper), p = report.inference(x)
    t = stats.ttest_1samp(x, 0.)
    np.testing.assert_allclose([lower, upper, p], [*t.confidence_interval(), t.pvalue])
    bca = stats.bootstrap((x,), np.mean, method="BCa", n_resamples=25000, random_state=42)
    np.testing.assert_allclose([lo, hi], bca.confidence_interval, atol=.04)
    assert report.inference(np.zeros(24)) == ([0.]*4, 1.)
    np.testing.assert_allclose(report.holm([.03, .001, .027, .8]), [.081, .004, .081, .8])


def test_exact_agc_and_script_parity():
    idx = torch.arange(1024)
    for tag in ev.AGC:
        y = ev.header_encode(idx, tag).squeeze(-1)
        assert torch.equal(ev.header_decode(y, torch.ones_like(y.real), tag), idx)
    script = torch.jit.script(v.wl_anchor)
    p = v.pilots(False, 4, idx.device).expand(4, -1, -1)
    args = p, p+.15*torch.randn_like(p), torch.randn(4, 16, 252, dtype=p.dtype), *torch.tensor([.025, .05])
    torch.testing.assert_close(script(*args), v.wl_anchor(*args))


def test_ood_laws_and_theory():
    unit = torch.ones((2, 16, 256), dtype=torch.complex64)
    def obs(c):
        return ch.channel(unit, c, torch.Generator().manual_seed(811))
    torch.testing.assert_close(obs("drift0"), obs("C1"))
    torch.testing.assert_close(obs("drift45")[..., -1]-obs("C1")[..., -1],
                               torch.full_like(unit[..., 0], np.exp(.25j*np.pi)-1))
    for name, alias in ch.ALIAS.items():
        torch.testing.assert_close(obs(name), obs(alias))
    theory = ch.theory()
    for ibo in ch.SWEEPS["Saleh"]:
        x = torch.linspace(0, 2, 100)
        np.testing.assert_allclose(v.saleh_gain(x, ibo), ch.gain(x.numpy(), "Saleh", ibo), atol=1e-6)
        rows = theory["PA"][f"Saleh_{ibo}"]["pilots"]
        for tag, row in rows.items():
            inv = 63/192 if tag == "Gaussian_frame64" else .25
            expected = row["abs_bias"]**2 + row["sampling_variance"] + 10**(-1.2)*inv
            np.testing.assert_allclose(expected, row["mse_12dB"])
