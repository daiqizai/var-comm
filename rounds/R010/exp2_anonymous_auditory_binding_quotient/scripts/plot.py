"""Two projections of the three-criterion, discrete Pareto sets."""
import os
from tempfile import TemporaryDirectory
import wire


def draw(rows, dest):
    with TemporaryDirectory() as tmp:
        os.environ['MPLCONFIGDIR'] = tmp
        import matplotlib as mpl
        mpl.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        with mpl.rc_context({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                             'axes.edgecolor':'#556372', 'text.color':'#14283D', 'svg.hashsalt':'R010'}):
            fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), sharex=True, sharey='row')
            fig.subplots_adjust(top=.81, bottom=.17, left=.09, right=.98, hspace=.2, wspace=.12)
            fig.text(.055, .935, 'Anonymous binding under correlated packet arrivals', fontsize=17, weight='bold')
            fig.text(.055, .88, '34 same-gender pairs   /   16 trials per pair   /   Marginal arrival probability 0.60 per terminal')
            types = [('Classical', 'o', '#006598'), ('Learned', '^', '#AD4100'), ('CalOpt split', 's', '#006953')]
            for j, joint in enumerate(sorted({r['p11'] for r in rows})):
                axes[0,j].set_title(f'Joint arrival {joint:.2f}', fontsize=11, weight='bold')
                for i, key in enumerate(['joint_binding_error', 'mel_nmse']):
                    ax = axes[i,j]
                    ax.grid(color='#E0E6EB', lw=.7)
                    ax.set_axisbelow(True)
                    for r in rows:
                        if r['p11'] != joint:
                            continue
                        kind = 2 if r['method']==wire.OPT else int(r['method'] in wire.LEARNED)
                        _, symbol, color = types[kind]
                        x, y = r['attributed_word_recall']*100, r[key]*100
                        ax.scatter(x, y, s=30, marker=symbol, ec=color, fc='none' if kind==1 else color, lw=1.1)
                        if r['pareto']:
                            ax.scatter(x, y, marker='o', s=145, ec='#1B2434', fc='none', lw=1, zorder=4)
                    ax.margins(x=.1, y=.15)
            axes[0,0].set_ylabel('Joint binding error (%)')
            axes[1,0].set_ylabel('Mel NMSE (%)')
            fig.text(.53, .085, 'Correctly attributed word recall (%)', ha='center')
            keys = [Line2D([], [], ls='', marker=m, mec=c, mfc='none' if m=='^' else c, label=t)
                    for t,m,c in types]
            keys.append(Line2D([], [], ls='', marker='o', ms=10, mec='#1B2434', mfc='none', label='Pareto optimal'))
            fig.legend(handles=keys, loc='lower center', ncol=4, frameon=False)
            fig.savefig(dest/'channel_correlation_pareto.png', dpi=170, metadata={'Software':'R010-EXP2'})
            plt.close(fig)
            return dict(matplotlib=mpl.__version__, dpi=170, dimensions=[1870,986])
