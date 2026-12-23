"""Release-only checks. No network, model, renderer, or cached assets required."""
import math
from pathlib import Path
from statistics import stdev
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_ieee_latex_manuscript as paper
import v31_publication_data as data


def test_pilot_geometry_and_column_gain():
    rings = np.asarray(data.constellation())
    p = np.exp(-1j * np.pi * np.arange(16)[:, None]**2 / 16) * rings
    time = np.fft.ifft(p, axis=0, norm="ortho")
    np.testing.assert_allclose((p**2).sum(1), 0, atol=1e-13)
    np.testing.assert_allclose(abs(time), abs(p), atol=1e-13)
    def pa(s):
        u = abs(s)**2 * 10**(-data.D["conditions"]["C2"][2] / 10)
        return s * (1+u**2)**(-.25) * np.exp(1j * np.pi/3 * u**2/(1+u**2))
    np.testing.assert_allclose(np.fft.fft(pa(time), axis=0, norm="ortho"), pa(p), atol=1e-13)


def test_publication_units_and_contrasts():
    assert data.row("Rapp1", data.W) == data.row("C2", data.W)
    assert data.row("C2", "Ramp") == data.D["sweeps"]["C2"]["Ramp"]
    assert data.row("drift0", data.W) == data.row("C1", data.W)
    for c in data.C:
        for tag in (data.L, data.B):
            assert len(data.row(c, tag)) == 5
        for tag in (data.H, data.G, data.Z, data.R):
            stats = data.row(c, tag)
            assert len(stats) == 9
            assert math.isclose(stats[1], stdev(stats[2:5]), abs_tol=1e-5)
            delta, lo, hi, lower, upper, p, adj = data.pair(c, tag)
            assert abs(delta - (data.row(c, data.W)[0] - stats[0])) < 1.1e-5
            assert lo < hi and lower <= delta <= upper and 0 <= p <= adj <= 1


def test_no_historical_fallback_and_complete_exports():
    with pytest.raises(ValueError):
        paper.build_manuscript({})
    tex = paper.build_manuscript()
    assert tex == paper.TEX.read_text()
    for i in range(7):
        (pdf,) = data.FIG.glob(f"figA{i}_*.pdf")
        assert pdf.name in tex
        for ext in ([".png", ".svg"] + ([".drawio", ".pptx", ".tex"] if not i else [])):
            assert pdf.with_suffix(ext).stat().st_size > 0
