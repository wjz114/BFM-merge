"""SEED-III response densities for the final merged models and the specialist."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results/maps'
PAPER = HERE.parents[2] / 'paper'
TRACKS = {'leaf': 'LEAF', 'cb': 'CBraMod', 'reve': 'REVE-base'}
CODES = ['000', '100', '111', 'expert']
TITLES = ['Uniform mean', 'Semantic regression', 'GAST-Mean', 'Specialist']
CLASSES = {'Negative': '#dc3655', 'Neutral': '#f19705', 'Positive': '#009875'}
INK = '#152b40'
CMAP = LinearSegmentedColormap.from_list('density', [
    'white', '#e3f5f9', '#addfed', '#6dbddf', '#308dcc', '#2462aa', '#193772', '#101c46'])
mpl.rcParams.update({'font.family': 'Lato', 'text.color': INK, 'axes.labelcolor': INK,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 10})


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def projection(track, kind):
    check = json.loads((OUT / f'{track}_checks.json').read_text())
    path = OUT / f'{track}_{kind}.npz'
    assert check['track'] == track and check['final_matrices'] == 39
    assert check['factorial'] == digest(HERE / 'results' / track / 'manifest.json')
    assert check['script'] == digest(HERE / 'extract_maps.py')
    with np.load(OUT / f'{track}_{kind}_projection.npz') as u:
        assert str(u['sha']) == check[kind] == digest(path)
        assert str(u['script']) == digest(HERE / 'project_maps.py')
        assert np.isfinite(u['xy']).all()
        return dict(u)


def frame(ax):
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(linewidth=.62, color='#c6d2dc')


def save(fig, name, directory=PAPER / 'figures/results'):
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(directory / f'{name}.{ext}', dpi=350)
    plt.close(fig)


def checks(a, model):
    """Count matched predictions before any projection, using every test trial."""
    for seed in range(3):
        ref = a[f'expert_{seed}'].astype(float)
        for code, method in zip(CODES[:-1], TITLES):
            z = a[f'{code}_{seed}'].astype(float)
            assert z.shape == ref.shape == (7620, 3) and np.isfinite(z).all()
            same = np.count_nonzero(z.argmax(1) == ref.argmax(1))
            delta = z - ref
            distance = np.linalg.norm(delta - delta.mean(1, keepdims=True), axis=1).mean()
            yield model, seed, method, len(z), same, same / len(z), distance


def response_row(axes, z, y):
    # One isotropic bandwidth and one coordinate frame for all four methods.
    lo, hi = z.min((0, 1)), z.max((0, 1))
    bw = max(hi - lo) * .029
    ratio = axes[0].get_window_extent().width / axes[0].get_window_extent().height
    height = max((hi - lo) / [ratio, 1]) + 6 * bw
    bounds = (lo + hi) / 2 + np.outer([-.5, .5], [ratio, 1]) * height
    x, v = [np.linspace(*b, n+1) for b, n in zip(bounds.T, [400, 300])]
    centers = [z[-1, y == k].mean(0) for k in range(3)]
    for ax, points in zip(axes, z):
        bins = np.histogram2d(*points.T, bins=[x, v])[0].T
        assert bins.sum() == len(y)
        density = gaussian_filter(bins, (bw / np.diff(v)[0], bw / np.diff(x)[0]), mode='constant')
        density /= density.max()
        ax.imshow(density, extent=bounds.T.flatten(), origin='lower', aspect='auto',
                  cmap=CMAP, norm=mpl.colors.PowerNorm(.62, vmin=0, vmax=1))
        ax.contour((x[1:]+x[:-1])/2, (v[1:]+v[:-1])/2, density, levels=[.06, .2, .45, .76],
                   colors='white', linewidths=.5, alpha=.72)
        for center, color in zip(centers, CLASSES.values()):
            ax.scatter(*center, marker='*', s=158, c=color, edgecolors='white', lw=.8, zorder=5)
        ax.set(xlim=bounds[:, 0], ylim=bounds[:, 1])
        frame(ax)


def main():
    fig, axes = plt.subplots(3, 4, figsize=(9, 5.98))
    fig.subplots_adjust(left=.043, right=.993, bottom=.012, top=.865, wspace=.047, hspace=.064)
    records = []
    for i, (track, model) in enumerate(TRACKS.items()):
        u = projection(track, 'emotion')
        idx = np.random.default_rng(42).choice(7620, size=1800, replace=False)
        np.testing.assert_array_equal(idx, u['idx'])
        assert u['xy'].shape == (4, 1800, 2)
        with np.load(OUT / f'{track}_emotion.npz') as a:
            if i == 0:
                labels = a['y']
            np.testing.assert_array_equal(labels, a['y'])
            records.extend(checks(a, model))
        response_row(axes[i], u['xy'], labels[idx])
        axes[i, 0].set_ylabel(model, fontsize=11.7, weight='bold')
    for ax, title in zip(axes[0], TITLES):
        ax.set_title(title, fontsize=11.6, weight='bold', pad=6)
    legend = fig.add_axes([0, .926, 1, .07])
    legend.set(xlim=(0, 1), ylim=(0, 1))
    legend.set_axis_off()
    legend.text(.045, .5, 'Specialist class centers', va='center', weight='bold')
    for x, (name, color) in zip([.233, .352, .457], CLASSES.items()):
        legend.scatter(x, .5, c=color, marker='*', s=130, lw=0)
        legend.text(x+.015, .5, name, va='center')
    legend.text(.615, .5, 'Relative density', va='center', weight='bold')
    legend.text(.77, .5, 'Low', ha='right', va='center')
    legend.imshow(np.linspace(0, 1, 256)[None, :]**.62, extent=(.779, .921, .34, .66),
                  aspect='auto', cmap=CMAP, interpolation='bilinear')
    legend.text(.93, .5, 'High', va='center')
    folder = HERE / 'alternate/seed-only'
    folder.mkdir(exist_ok=True, parents=True)
    save(fig, 'fig5-response-geometry', folder)
    with (folder / 'fig5-response-checks.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['backbone', 'seed', 'method', 'n_trials', 'matches_specialist',
                         'agreement', 'mean_centered_logit_l2'])
        writer.writerows(records)


if __name__ == '__main__':
    main()
