"""Draw the measured FPR grids using a shared color scale. No plotting dependencies."""
import json
from math import ceil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = [("bilateral", "Bilateral"), ("gamma0", "VAE blend · γ=0"), ("vae_raw", "Raw VAE")]


def plot(summary):
    series = summary["phase"]
    fields = {(s, a): [100*p["FPR_gap"]["mean"] for p in series[s][a]["points"]]
              for s in ("0.00", "0.20") for a, _ in ARMS}
    numbers = sum(fields.values(), [])
    low, high = int(min(numbers)), ceil(max(numbers))
    output = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 890" role="img">',
              '<title>False-bridge percentage by observation noise, receiver and crop offset</title>',
              '<rect width="1110" height="890" fill="white"/>',
              '<g font-family="Arial, sans-serif" font-variant-numeric="tabular-nums">']

    def text(x, y, value, size=13, color="#17324c", align="middle", weight=400):
        output.append(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" '
                      f'font-size="{size}" font-weight="{weight}">{value}</text>')

    def box(x, y, w, h, u):
        rgb = tuple(round(a*(1-u)+b*u) for a, b in zip((238, 248, 241), (7, 64, 101)))
        output.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="rgb{rgb}"/>')

    text(30, 34, "False bridges across the 64 crop offsets", 24, align="start", weight=600)
    gaps = summary["phase_pairs"]["gaps"]
    text(30, 60, f"Each cell shows FPR (%) on the same {gaps} gaps. Rows give dy and columns give dx in source pixels.",
         15, "#46647a", "start")
    for j in range(100):
        box(844+2*j, 22, 2, 14, j/99)
    text(833, 34, f"{low}%", align="end")
    text(1055, 34, f"{high}%", align="start")
    for col, (arm, label) in enumerate(ARMS):
        x = 85+col*355
        text(x+144, 98, label, 19, weight=600)
        for group, sigma in enumerate(("0.00", "0.20")):
            y = 146+group*385
            text(x+144, y-24, f"σ = {sigma}", 15)
            for i in range(8):
                text(x+18+36*i, y-6, i, color="#46647a")
                text(x-14, y+22+36*i, i, color="#46647a")
            for i, val in enumerate(fields[sigma, arm]):
                row, column = divmod(i, 8)
                xx, yy = x+36*column, y+36*row
                u = (val-low)/(high-low)
                box(xx, yy, 35, 35, u)
                text(xx+17.5, yy+22, f"{val:.1f}", 13, "white" if u > .56 else "#092842")
            spread = 100*series[sigma][arm]["range"]["mean"]
            sd = 100*series[sigma][arm]["std"]["mean"]
            text(x+144, y+312, f"Range {spread:.2f} pp    ·    SD {sd:.2f} pp", 15, weight=600)
    text(30, 876, "BSDS300 development evaluation    /    100 images    /    pp = percentage points",
         14, "#46647a", "start")
    output.append("</g></svg>")
    return "\n".join(output)+"\n"


if __name__ == "__main__":
    (HERE/"phase_grid.svg").write_text(plot(json.loads((HERE/"dev_summary.json").read_text())))
