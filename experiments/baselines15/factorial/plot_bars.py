"""Render the locked ten-task factorial ablations from paper CSVs, without inference."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

PAPER = Path(__file__).resolve().parents[3] / 'paper'
OUT = Path(__file__).resolve().parent / 'alternate'
TRACKS = {'leaf': 'LEAF', 'cb': 'CBraMod', 'reve': 'REVE-base'}
INK = '#192c40'
COLORS = ['#97B9DA', '#11786E']
ERR = dict(ecolor=INK, lw=1, capsize=2.3, capthick=1)
mpl.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans', 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'axes.spines.bottom': False,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def load(kind, key):
    with (PAPER / 'data' / f'factorial-{kind}.csv').open() as f:
        return {(r['backbone'], r[key]): r for r in csv.DictReader(f) if r['metric'] == 'ten'}


def save(fig, name):
    for fmt in ('pdf', 'svg', 'png'):
        fig.savefig(OUT / f'{name}.{fmt}', dpi=350, bbox_inches='tight', pad_inches=.065)
    plt.close(fig)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#dae2e8', lw=.65)
    ax.axhline(0, color='#536778', lw=.9)
    ax.tick_params(length=0, pad=5)


def factorial(cells, gain=False):
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.15), sharey=True)
    fig.subplots_adjust(top=.79, bottom=.21, left=.066, right=.996, wspace=.085)
    for i, (key, title) in enumerate(TRACKS.items()):
        ax = axes[i]
        style(ax)
        ax.set_title(title, weight='bold', fontsize=13, pad=9)
        ax.set_xlim(-.52, 3.52)
        ax.set_xticks(range(4), ['Neither', 'T', 'P', 'P + T'])
        ax.set_ylim((-2.2, 8.3) if gain else (0, 70))
        ax.set_yticks(range(-2, 9, 2) if gain else range(0, 71, 10))
        def scores(code):
            r = cells[key, f'SPT_{code:03b}']
            v = np.array([float(r[f'seed{s}']) for s in range(3)])
            np.testing.assert_allclose([v.mean(), v.std(ddof=1)], [float(r['mean_pct']), float(r['sd_pct'])])
            return v
        for s, color in enumerate(COLORS):
            vals = np.stack([scores(4*s+j) for j in range(4)])
            if gain:
                vals -= scores(0)
            means, sd = vals.mean(axis=1), vals.std(axis=1, ddof=1)
            x = np.arange(4) + (s-.5)*.422
            ax.bar(x, means, width=.38, color=color, yerr=sd, error_kw=ERR)
            for j, (xx, y, err) in enumerate(zip(x, means, sd)):
                ax.annotate(f'{y:.2f}', (xx, y+err), xytext=(0, 4), textcoords='offset points',
                            ha='center', fontsize=9, weight='bold' if j==3 and s else 'normal')
    axes[0].set_ylabel('Gain over mean merge (pp)' if gain else 'Balanced accuracy (%)')
    fig.legend([Patch(color=c) for c in COLORS], ['Without semantic regression', 'With semantic regression'],
               ncol=2, loc='upper center', frameon=False, handlelength=1.4, bbox_to_anchor=(.525,1.03))
    fig.text(.53, .037, 'P = subspace protection       T = transport       Error bars show ±1 SD across three seeds',
             ha='center', fontsize=10)
    save(fig, 'ablation-gains' if gain else 'ablation-factorial')


def removal(cells, effects):
    fig, ax = plt.subplots(figsize=(10.6, 4.3))
    fig.subplots_adjust(left=.1, right=.99, top=.845, bottom=.205)
    style(ax)
    ax.set_ylim(-.51, 7.15)
    ax.set_yticks(range(7))
    ax.set_ylabel('Balanced accuracy drop (pp)')
    ax.set_xticks([0, 1, 2, 3.14], ['Semantic regression', 'Subspace protection', 'Transport', 'All three'])
    ax.axvline(2.57, lw=.9, color='#aab9bf', ls='--')
    ax.set_xlim(-.47, 3.61)
    for i, (track, name) in enumerate(TRACKS.items()):
        rows = [effects[track, 'full_minus_without_' + f] for f in 'SPT']
        rows.append(effects[track, 'full_minus_mean'])
        v, low, high = [np.array([float(r[k]) for r in rows])
                        for k in ('delta_pp','ci_low_pp','ci_high_pp')]
        np.testing.assert_allclose(v, [float(cells[track, 'SPT_111']['mean_pct']) -
                                       float(cells[track, 'SPT_'+bits]['mean_pct'])
                                       for bits in ['011','101','110','000']])
        x = np.array([0, 1, 2, 3.14]) + (i-1)*.26
        ax.bar(x, v, width=.225, color=['#396BA6','#DC8B36','#11786E'][i], label=name,
               yerr=[v-low,high-v], error_kw=ERR)
        for xx, yy, hi in zip(x, v, high):
            ax.annotate(f'{yy:.2f}', (xx, hi), xytext=(0, 4), textcoords='offset points',
                        ha='center', fontsize=10)
    ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(.5,1.015), frameon=False, handlelength=1.4)
    fig.text(.545, .024, 'Component removed from GAST-Mean  ·  95% paired participant bootstrap intervals',
             ha='center', fontsize=10)
    save(fig, 'ablation-removal')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--include-absolute', action='store_true')
    parser.add_argument('--include-gains', action='store_true')
    args = parser.parse_args()
    cells = load('cells', 'cell')
    if args.include_absolute:
        factorial(cells)
    if args.include_gains:
        factorial(cells, gain=True)
    removal(cells, load('effects', 'contrast'))
