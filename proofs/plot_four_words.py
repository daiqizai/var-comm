"""Plot the actual frontiers on the q=20 source of checks/four_words.py."""
import csv
from fractions import Fraction as F
import os
from pathlib import Path
import sys

os.environ.setdefault('SOURCE_DATE_EPOCH', '1798300800')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK = '#152C45'
BLUE = '#005B9A'
RUST = '#AD4216'
GRAY = '#566779'
GRID = '#D5DFE6'
DATA = Path(__file__).resolve().parents[1]/'checks'/'expected'/'four_words.csv'


def plot(out):
    out.mkdir(exist_ok=True, parents=True)
    with DATA.open() as f:
        rows = [r for r in csv.DictReader(f) if r['q']=='20']
    assert [F(r['qu']) for r in rows] == [F(i, 4) for i in range(7)]
    assert F(rows[4]['gap']) == F(1, 8)

    def pct(col):
        return [float(100*F(r[col])) for r in rows]
    delivery, joint, switch = map(pct, ('u', 'joint', 'switch'))
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 13.5, 'axes.titlesize': 15,
        'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 1,
        'axes.labelcolor': INK, 'text.color': INK, 'axes.edgecolor': GRAY,
        'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    fig = plt.figure(figsize=(6.9, 6.28))
    slots = fig.add_axes((.012, .554, .976, .446))
    slots.set(xlim=(0, 1), ylim=(0, 1))
    slots.axis('off')
    slots.text(0, .915, 'A   Four words per draw', weight='bold', fontsize=15)
    slots.text(.992, .915, '20 records', ha='right', color=GRAY, fontsize=13)
    slots.text(.011, .763, 'Codebook', fontsize=12.8, color=GRAY)
    slots.text(.475, .763, 'Decoded payload and action', ha='center', fontsize=12.8, color=GRAY)
    for x, title in [(.813, 'Delivery'), (.95, 'Error')]:
        slots.text(x, .763, title, ha='center', color=GRAY, fontsize=12.8)
    slots.plot([0, 1], [.723]*2, color=GRID, lw=1)
    books = [
        ('Joint', BLUE, ['A0', 'A1', 'A2', 'B0'], {0}, 4, joint),
        ('Low', RUST, ['A1', 'A2', 'B0', 'B0'], {2}, 2, switch),
        ('High', RUST, ['A0', 'A1', 'A2', 'B0'], {0, 1}, 6, switch),
    ]
    for j, (name, color, codes, declared, ix, errors) in enumerate(books):
        y = .613-j*.185
        slots.text(.011, y, name, va='center', weight='bold', color=color)
        for i, name in enumerate(codes):
            x = .278+.131*i
            dark = i in declared
            slots.add_patch(Rectangle((x-.057, y-.072), .114, .144, ec=INK,
                                      fc=INK if dark else 'white', lw=1.25))
            slots.text(x, y, name, ha='center', va='center', color='white' if dark else INK,
                       weight='bold', fontsize=13)
        for x, value in [(.813, delivery[ix]), (.95, errors[ix])]:
            slots.text(x, y, f'{value:g}%', ha='center', va='center')
    for x, dark, title in [(.216, True, 'Record declared'), (.565, False, 'Record erased')]:
        slots.add_patch(Rectangle((x, .018), .035, .079, fc=INK if dark else 'white', ec=INK))
        slots.text(x+.05, .058, title, va='center', fontsize=12.6)
    fig.text(.012, .481, 'B   Minimum error on this source', fontsize=15, weight='bold')
    ax = fig.add_axes((.154, .116, .805, .337))
    ax.set(xlim=(-.09, 7.67), ylim=(-.85, 21.65), xticks=[0, 2.5, 5, 7.5],
           xticklabels=['0', '2.5', '5', '7.5'], yticks=[0, 5, 10, 15, 20],
           xlabel='Minimum delivery (%)', ylabel='Decision error (%)')
    ax.grid(axis='y', lw=.93, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=3.6, width=1)
    ax.plot(delivery, switch, color=RUST, lw=2.7)
    ax.plot(delivery, joint, color=BLUE, lw=2.7, dashes=(5, 2))
    for i in (2, 6):
        ax.plot(delivery[i], switch[i], 's', color=RUST, ms=7.5)
    ax.annotate('Low', (2.5, 5), (-11, 10), textcoords='offset points',
                ha='right', color=RUST, fontsize=12.4)
    ax.annotate('High', (7.5, 20), (-28, 1), textcoords='offset points',
                ha='right', color=RUST, fontsize=12.4)
    ax.text(.19, 16.3, 'One fallback', color=RUST, weight='bold')
    ax.text(.19, 12.1, 'Low and High mixed', fontsize=12.5, color=RUST)
    ax.annotate('', xy=(5, 12.5), xytext=(5, 0),
                arrowprops={'arrowstyle': '<->', 'color': INK, 'lw': 1.7,
                            'shrinkA': 2, 'shrinkB': 3, 'mutation_scale': 13})
    ax.text(4.72, 5.47, '12.5 pp', ha='right', weight='bold', fontsize=13)
    ax.text(6.96, 2.06, 'Joint', ha='center', color=BLUE, weight='bold')
    for loss, color in [(switch, RUST), (joint, BLUE)]:
        ax.scatter([5], [loss[4]], color=color, edgecolor='white', s=100, linewidth=1.5,
                   clip_on=False, zorder=5)
    fig.savefig(out/'four_words.pdf', metadata={'Title': 'Four words on one source'})
    fig.savefig(out/'four_words.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
