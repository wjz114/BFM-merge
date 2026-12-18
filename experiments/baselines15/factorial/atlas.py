"""Supplementary GAST-Mean UMAPs from query-averaged features before class scoring."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plot_maps import TRACKS, frame, projection, save

TASKS = [
    ('MI_OpenBMI', 'OpenBMI MI', '#2c50af'),
    ('MI_Cho2017', 'Cho2017', '#459deb'),
    ('EMO_SEED_4_seg4', 'SEED-IV', '#b22874'),
    ('EMO_SEED_5_seg4', 'SEED-V', '#804bcd'),
    ('SSVEP_OpenBMI', 'OpenBMI SSVEP', '#d89506'),
    ('MI_BCIC_IV2a', 'BCIC IV-2a', '#008d89'),
    ('MI_BCIC_Upperlimb', 'Upper limb', '#69a732'),
    ('EMO_SEED_3_seg4', 'SEED-III', '#f56540'),
    ('Workload', 'Workload', '#92422a'),
    ('ADHD_AliMotie', 'ADHD', '#263a4d'),
]
# Labels alone are positioned by hand. The leader endpoints follow the data.
GROUPS = [('OpenBMI', [0, 4]), ('Cho2017', [1]), ('SEED', [2, 3, 7]), ('IV-2a', [5]),
          ('Upper limb', [6]), ('Workload', [8]), ('ADHD', [9])]
CALLOUTS = {
    'leaf': [(.59, .54), (.62, .16), (.14, .13), (.25, .91), (.20, .48), (.82, .26), (.84, .81)],
    'cb': [(.48, .84), (.16, .35), (.37, .56), (.78, .14), (.39, .31), (.74, .90), (.87, .43)],
    'reve': [(.39, .26), (.14, .79), (.36, .93), (.13, .33), (.78, .84), (.33, .10), (.84, .27)]
}


def atlas():
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.92))
    fig.subplots_adjust(left=.009, right=.991, top=.91, bottom=.155, wspace=.039)
    names, labels, colors = zip(*TASKS)
    for ax, (track, title) in zip(axes, TRACKS.items()):
        u = projection(track, 'atlas')
        assert list(u['tasks']) == list(names) and u['xy'].shape == (2400, 2)
        z = u['xy']
        xy = (z - (z.min(0) + z.max(0)) / 2) / (np.ptp(z, axis=0).max() * 1.18) + .5
        idx = np.random.default_rng(53).permutation(len(z))
        ax.scatter(*xy[idx].T, c=np.repeat(colors, 240)[idx], s=6.3, lw=0, alpha=.75,
                   rasterized=True, zorder=2)
        frame(ax)
        ax.set_title(title, fontsize=12, weight='bold', pad=6)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect='equal')
        for (text, ids), pos in zip(GROUPS, CALLOUTS[track]):
            groups = [[0], [4]] if track == 'reve' and text == 'OpenBMI' else [ids]
            for group in groups:
                point = np.median(xy.reshape(10, 240, 2)[group], axis=(0, 1))
                ax.annotate('', xy=point, xytext=pos,
                            arrowprops=dict(arrowstyle='-', color='#8395a3', lw=.8, shrinkB=5, shrinkA=0),
                            zorder=1)
            ax.text(*pos, text, ha='center', va='center', fontsize=9,
                    bbox=dict(facecolor='white', edgecolor='none', pad=1.4), zorder=3)
    handles = [Line2D([], [], marker='o', ms=6.7, mew=0, color=colors[k], label=labels[k], ls='')
               for k in [0, 4, 1, 5, 6, 9, 7, 2, 3, 8]]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=9.7,
               handletextpad=.13, columnspacing=2.35, borderaxespad=.05)
    save(fig, 'umap-tasks')


if __name__ == '__main__':
    atlas()
