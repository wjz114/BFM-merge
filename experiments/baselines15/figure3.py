"""Reproduce the paper's two trajectory panels and all seed-level data."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = ROOT / 'paper/data'
FIG = ROOT / 'paper/figures/results'
sys.path.insert(0, str(ROOT / 'sites/gast-fieldguide'))
import build_trajectories as old

STYLES = {
    'gast_mean': ('GAST-Mean', '#006852', 'o', '-'),
    'wudi': ('WUDI', '#ba4413', 'D', '-'),
    'jnsp': ('JNSP', '#4937b2', 's', '-'),
    'arithmetic': ('Task Arithmetic', '#2875ab', '^', '--'),
    'ties': ('TIES', '#b48813', 'v', '--'),
    'dare_ties': ('DARE-TIES', '#b85893', 'x', ':'),
    'tsv_global': ('TSV-Global', '#51879a', 'P', '-.'),
    'joint10': ('Joint', '#404751', None, ':'),
}
METRICS = {
    'ten': ('All ten tasks', range(6)),
    'retention': ('Five source tasks', range(6)),
    'acquired': ('All arrivals to date', range(1, 6)),
    'plasticity': ('Newest arrival', range(1, 6)),
    'fwt': ('Forward transfer', range(5)),
    'bwt': ('Backward transfer', range(2, 6)),
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(track):
    raw = old.load(track)
    root = HERE / 'stages' / track
    end = HERE / 'final' / track
    manifest = read(root / 'manifest.json')
    assert manifest['order'] == old.ARRIVAL and manifest['tasks'] == old.TASKS
    assert manifest['endpoint'] == sha(end / 'manifest.json')
    assert manifest['script'] == sha(HERE / 'stages.py')
    seal = sha(root / 'manifest.json')
    for d in old.TASKS:
        shard, last = read(root / f'{d}.json'), read(end / f'{d}.json')
        assert shard['seal'] == seal and last['seal'] == manifest['endpoint']
        assert shard['trials'] == last['trials']
        for seed in range(3):
            row = raw[d][seed]
            ref = row['source']['native']['confusion']
            mid = shard['seeds'][seed]
            assert mid['source']['confusion'] == ref
            for method in ('wudi', 'jnsp'):
                for k in range(1, 6):
                    key = f'{method}/{k}'
                    val = mid[key] if k < 5 else last['seeds'][seed][method]['native']
                    cm = val['confusion']
                    assert list(map(sum, cm)) == list(map(sum, ref))
                    assert abs(mean(r[i]/sum(r) for i, r in enumerate(cm)) - val['bacc']) < 1e-6
                    row[key] = {'native': val}
    return raw


def compute():
    points, tasks = {}, []
    for track in old.TRACKS:
        raw = load(track)
        for m in STYLES:
            for metric, (_, ks) in METRICS.items():
                for k in ks:
                    if metric == 'acquired':
                        vals = [mean(old.score(raw, m, k, d, s) for d in old.ARRIVAL[:k]) for s in range(3)]
                    else:
                        vals = [old.metric(raw, m, metric, k, s) for s in range(3)]
                    points[track, metric, m, k] = vals
            for k in range(6):
                for d in old.TASKS:
                    tasks.append([track, m, k, d, *[old.score(raw, m, k, d, s) for s in range(3)]])
    with (DATA / 'locked-trajectories.csv').open() as f:
        for r in csv.DictReader(f):
            if r['method'] in STYLES:
                key = r['backbone'], r['metric'], r['method'], int(r['k'])
                assert abs(points[key][int(r['seed'])] - float(r['value'])) < 1e-6
    with (HERE / 'final/comparison.csv').open() as f:
        for r in csv.DictReader(f):
            if r['method'] not in ('wudi', 'jnsp') or r['metric'] in ('ood', 'blind_lr'):
                continue
            metric = {'ten':'ten', 'src':'retention', 'exp':'acquired'}[r['metric']]
            track = next(t for t, name in old.TRACKS.items() if name == r['backbone'])
            assert abs(mean(points[track, metric, r['method'], 5]) - float(r['mean_pct'])) < 1e-4
    with (DATA / 'fig3-trajectories.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow('backbone metric method k mean sd seed0 seed1 seed2'.split())
        for key, vals in points.items():
            w.writerow([*key, mean(vals), stdev(vals), *vals])
    with (DATA / 'fig3-per-task.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow('backbone method k dataset seed0_pct seed1_pct seed2_pct'.split())
        w.writerows(tasks)
    with (DATA / 'fig3-ten.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow('backbone method k0 k1 k2 k3 k4 k5 auc_mean auc_sd'.split())
        for track in old.TRACKS:
            for method in STYLES:
                scores = np.array([points[track, 'ten', method, k] for k in range(6)])
                auc = (scores[:-1] + scores[1:]).mean(axis=0) / 2
                w.writerow([track, method, *scores.mean(axis=1), auc.mean(), auc.std(ddof=1)])
    return points


def plot(points, metrics, stem):
    mpl.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#c4cbd2', 'xtick.color': '#364552', 'ytick.color': '#364552',
                         'axes.labelcolor': '#182735', 'text.color': '#182735', 'pdf.fonttype': 42,
                         'svg.fonttype': 'none'})
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.2))
    fig.subplots_adjust(left=.083, bottom=.112, right=.986, top=.858, hspace=.36, wspace=.185)
    for i, metric in enumerate(metrics):
        title, ks = METRICS[metric]
        x = np.array(list(ks))
        for j, (track, name) in enumerate(old.TRACKS.items()):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(name, fontsize=13, fontweight='bold', pad=10)
            if j == 0:
                unit = 'Change (pp)' if metric in ('bwt', 'fwt') else 'BAcc (%)'
                ax.set_ylabel(f'{title}\n{unit}', fontsize=10, fontweight='medium', labelpad=6)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#e2e7eb', lw=.7)
            ax.tick_params(length=0, pad=4, labelsize=9.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.set_xticks(x)
            ax.set_xlim(x[0]-.13, x[-1]+.13)
            if metric in ('fwt', 'bwt'):
                ax.axhline(0, lw=.9, color='#838a91', zorder=1)
            for m in reversed(STYLES):
                if m == 'joint10' and metric in ('fwt', 'bwt'):
                    continue
                _, color, marker, style = STYLES[m]
                vals = np.array([points[track, metric, m, k] for k in x])
                y, sd = vals.mean(axis=1), vals.std(axis=1, ddof=1)
                if m in ('gast_mean', 'wudi', 'jnsp'):
                    ax.fill_between(x, y-sd, y+sd, color=color, alpha=.095, lw=0)
                ax.plot(x, y, color=color, marker=marker, ls=style, ms=4.3 if m=='gast_mean' else 3.6,
                        lw=2.4 if m=='gast_mean' else (1.75 if m in ('wudi','jnsp') else 1.25),
                        clip_on=True)
    handles = [Line2D([], [], color=c, marker=mk, ls=ls, label=label, lw=2, ms=5)
               for label, c, mk, ls in STYLES.values()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52,.999), ncol=4,
               frameon=False, handlelength=2.7, columnspacing=2.8, fontsize=10.5)
    fig.text(.53,.052,'Number of incorporated experts', ha='center', fontsize=11, weight='medium')
    fig.text(.53,.019,'1   IV-2a      ·      2   Upperlimb      ·      3   SEED-3      ·      4   Workload      ·      5   ADHD',
             ha='center', fontsize=9.5, color='#485663')
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(FIG / f'{stem}.{ext}', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    values = compute()
    plot(values, ['ten', 'retention', 'acquired'], 'fig3-continual-merging')
    plot(values, ['plasticity', 'fwt', 'bwt'], 'fig3-transfer')
