"""Publication plot from the paired factorial results."""
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from factorial_stats import PAPER, TRACKS

mpl.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False})
with (PAPER / 'data/factorial-effects.csv').open() as f:
    results = {(r['backbone'], r['contrast']): r for r in csv.DictReader(f) if r['metric']=='ten'}
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1))
fig.subplots_adjust(left=.175, right=.985, bottom=.19, top=.86, wspace=.14)
labels = ['Semantic regression', 'Protection', 'Transport', 'S × P', 'S × T', 'P × T', 'S × P × T']
keys = ['S', 'P', 'T', 'SP', 'ST', 'PT', 'SPT']
for j, (ax, (track, name)) in enumerate(zip(axes, TRACKS.items())):
    ax.set_title(name, fontsize=12, weight='bold', pad=10)
    ax.set_xlim(-1.55, 5.55)
    ax.set_ylim(6.55, -.55)
    ax.set_yticks(range(7), labels if not j else ['']*7)
    ax.set_xticks(range(-1, 6))
    ax.tick_params(length=0, pad=6)
    ax.spines['bottom'].set_color('#B7C2C4')
    ax.axvline(0, color='#65717D', lw=1)
    ax.axhline(2.5, color='#B7C2C4', lw=.8)
    ax.grid(axis='x', color='#E6ECEC', lw=.6)
    for i, key in enumerate(keys):
        row = results[track, key]
        m, l, h = (float(row[k]) for k in ('delta_pp', 'ci_low_pp', 'ci_high_pp'))
        color = '#006854' if i < 3 else '#48479B'
        ax.errorbar(m, i, xerr=[[m-l],[h-m]], fmt='o', color=color, capsize=3, lw=1.7, ms=5.5)
        ax.text(l-.18 if h>4.4 else h+.18, i, f'{m:+.2f}', ha='right' if h>4.4 else 'left',
                va='center', fontsize=9, color=color)
fig.text(.57, .045, 'Ten-task balanced accuracy contrast (percentage points)  ·  95% participant bootstrap intervals',
         ha='center', fontsize=10)
for ext in ('png','pdf','svg'):
    fig.savefig(PAPER / 'figures/results' / f'factorial-effects.{ext}', dpi=300)
