"""Reproduce the archived motor imagery analysis from locked IV-2a confusion counts, without inference."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / 'alternate'
MODELS = {'leaf': 'LEAF', 'cb': 'CBraMod', 'reve': 'REVE-base'}
LABELS = ['Left', 'Right', 'Foot', 'Tongue']
INK = '#192c40'
NEG, POS = '#a94812', '#006863'


def read(track, writer):
    data = json.loads((HERE / 'results' / track / 'MI_BCIC_IV2a.json').read_text())
    assert len(data['seeds']) == 3 and data['trials'] == 1152
    means = []
    for code in ('011', '111'):
        pairs = []
        for seed, row in enumerate(data['seeds']):
            cell = row[code]
            subjects = np.asarray(cell['subjects'])
            assert subjects.shape == (2, 4, 4)
            np.testing.assert_array_equal(subjects.sum(0), cell['native']['confusion'])
            pair = []
            for view, n in [('native', 4), ('blind', 2)]:
                counts = np.asarray(cell[view]['confusion'])
                np.testing.assert_array_equal(counts.sum(1), np.full(n, 288))
                rates = counts / counts.sum(1, keepdims=True)
                np.testing.assert_allclose(rates.diagonal().mean(), cell[view]['bacc'], atol=1e-6)
                for i, j in np.ndindex(n, n):
                    writer.writerow([MODELS[track], seed, code, view, LABELS[i], LABELS[j],
                                     counts[i, j], counts[i].sum()])
                pair.append(100 * rates)
            pairs.append(pair)
        means.append([np.mean(v, axis=0) for v in zip(*pairs)])
    native, binary = [on - off for off, on in zip(*means)]
    change = [native.diagonal()[2:].mean(), native.diagonal()[:2].mean(), binary.diagonal().mean()]
    print(track, 'four-way', native.diagonal().mean(), 'group changes', change,
          'binary per hand', binary.diagonal(), 'foot/tongue to hand',
          [a[2:, :2].sum(1).mean() for a, b in means])
    return native, change


def signed(x):
    return f'{x:+.1f}'.replace('-', '−') if abs(x) >= .05 else '0.0'


def render(results):
    mpl.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 10,
                         'text.color': INK, 'xtick.color': INK, 'ytick.color': INK})
    cmap = mpl.colors.LinearSegmentedColormap.from_list('shift', [NEG, '#fafaf8', POS])
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.05), height_ratios=[4, 1.42])
    fig.subplots_adjust(left=.185, right=.985, top=.825, bottom=.065, wspace=.14, hspace=.24)
    fig.text(.02, .963, '(a)  Prediction shifts with semantic regression (pp)', weight='bold', fontsize=11)
    for col, (name, (matrix, changes)) in enumerate(results.items()):
        ax, sub = axes[:, col]
        im = ax.imshow(matrix, cmap=cmap, vmin=-50, vmax=50, aspect='auto')
        ax.set_title(name, weight='bold', fontsize=11, pad=6)
        ax.set_xticks(range(4), LABELS, fontsize=9)
        ax.set_yticks(range(4), LABELS if not col else [])
        if not col:
            ax.set_ylabel('True class', color=INK)
        for i, j in np.ndindex(4, 4):
            val = matrix[i, j]
            ax.text(j, i, signed(val), ha='center', va='center',
                    color='white' if abs(val) >= 32 else INK,
                    weight='bold' if i == j else 'normal')
        ax.axvline(1.5, color=INK, lw=.7)
        ax.axhline(1.5, color=INK, lw=.7)
        sub.set(xlim=(-45, 65), ylim=(2.5, -.5))
        sub.set_yticks(range(3), ['Foot / Tongue · 4-way', 'Left / Right · 4-way',
                                  'Left / Right · 2-way'] if not col else [], fontsize=9)
        sub.set_xticks([])
        sub.axvline(0, color=INK, lw=.7)
        for y, x in enumerate(changes):
            color = POS if x >= 0 else NEG
            sub.barh(y, x, height=.5, color=color)
            sub.text(x + (1.4 if x >= 0 else -1.4), y, signed(x), va='center',
                     ha='left' if x >= 0 else 'right', color=color, weight='bold')
        for a in (ax, sub):
            a.tick_params(length=0)
            a.spines[:].set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_axes([.69, .962, .28, .018]),
                      orientation='horizontal', ticks=[-50, -25, 0, 25, 50])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8, pad=1)
    fig.text(.02, .26, '(b)  Change in mean recall by label pair (pp)', weight='bold', fontsize=11)
    for fmt in ('png', 'pdf', 'svg'):
        fig.savefig(ARCHIVE / f'fig4-motor-imagery.{fmt}', dpi=350,
                    bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


if __name__ == '__main__':
    with (ARCHIVE / 'fig4-motor-imagery.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['backbone', 'seed', 'cell', 'view', 'true', 'predicted', 'count', 'support'])
        render({name: read(track, writer) for track, name in MODELS.items()})
