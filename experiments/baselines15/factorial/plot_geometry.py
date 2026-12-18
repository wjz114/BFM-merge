"""LEAF Figure 3-style geometry for the merged LEAF head.

Panels follow the LEAF instruction analysis: intra-class variance, inter-class
distance, and a UMAP of trial embeddings with textual class prototypes.
Conditions are the factorial endpoint cells on the locked final split, not
LEAF's instruction levels.

Each trial is the L2-normalized attention feature that SpectralEvidence reads
for that trial's true class. The prototype is the L2-normalized text readout
in the same space, which is the vector the classifier dots with that feature.
A fixed-query control repeats the geometry using only the first class query,
so class separation that exists without selecting the true-class query can be
distinguished from separation created by the query itself. Tower features are
computed once per seed because the top weights do not differ across cells.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import umap
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build import anchors, p
from final_test import read_final
from run import make_cells

OUT = HERE / 'results' / 'geometry'
CACHE = OUT / 'leaf_attended.npz'
DATASETS = (
    ('MI_OpenBMI', 'OpenBMI-MI'),
    ('EMO_SEED_5_seg4', 'SEED-V'),
    ('SSVEP_OpenBMI', 'OpenBMI-SSVEP'),
)
CODES = ('000', '100', '111')
NAMES = {'000': 'Mean', '100': 'Semantic', '111': 'GAST'}
COND_COLORS = {'000': '#9AA0A6', '100': '#4C78A8', '111': '#E45756'}
CLASS_COLORS = ('#4C78A8', '#F58518', '#54A24B', '#E45756', '#B279A2', '#72B7B2')
PER_CLASS = 300


def intra_inter(z, y, n_classes):
    means = []
    variances = []
    for label in range(n_classes):
        points = z[y == label]
        center = points.mean(axis=0)
        means.append(center)
        variances.append(np.mean(np.sum((points - center) ** 2, axis=1)))
    centers = np.stack(means)
    gaps = [
        np.linalg.norm(centers[i] - centers[j])
        for i in range(n_classes) for j in range(i + 1, n_classes)
    ]
    return float(np.mean(variances)), float(np.mean(gaps)), centers


def prototype_cosine(centers, prototypes):
    center_norm = np.linalg.norm(centers, axis=1, keepdims=True)
    return float(np.mean(np.sum(centers * prototypes, axis=1) / center_norm[:, 0]))


def attended_features(evidence, tower, task_ctx):
    text = anchors(task_ctx).float()
    queries = evidence.query(text)
    readout = evidence.readout(text)
    chunks = []
    for chunk in tower.split(128):
        query = queries.expand(len(chunk), -1, -1)
        tokens = evidence.tokens(chunk.float())
        local, weights = evidence.attention(query, tokens, tokens, need_weights=True)
        features = evidence.norm(local)
        if evidence.moments:
            pooled = weights @ tokens
            variance = (weights @ tokens.square() - pooled.square()).clamp_min(1e-6).log()
            features = torch.cat([features, F.layer_norm(variance, (variance.shape[-1],))], dim=-1)
        chunks.append(features)
    return torch.cat(chunks), readout


def trial_geometry(head, feats, labels, task_ctx):
    spectral = head.band_count * head.words
    tower = feats[:, :-spectral]
    evidence = head.tower_head
    if tower.shape[-1] != evidence.tokens.in_features:
        raise ValueError((tower.shape, evidence.tokens.in_features))
    features, readout = attended_features(evidence, tower, task_ctx)
    if features.shape[1:] != readout.shape:
        raise ValueError((features.shape, readout.shape))
    index = torch.arange(len(features), device=features.device)
    target = labels.to(features.device)
    embedding = F.normalize(features[index, target], dim=-1)
    fixed = F.normalize(features[:, 0], dim=-1)
    prototype = F.normalize(readout, dim=-1)
    return (
        embedding.cpu().numpy().astype(np.float32),
        fixed.cpu().numpy().astype(np.float32),
        prototype.cpu().numpy().astype(np.float32),
    )


@torch.inference_mode()
def collect(device):
    banks = [make_cells('leaf', seed) for seed in range(3)]
    base = p.make_backbone('leaf').to(device).eval()
    model = p.make_model('leaf', base, 0).to(device).eval()
    ctx = p.contexts(p.TASKS, device)
    payload = {}
    rows = []
    for dataset, _title in DATASETS:
        batch = {k: v.to(device) for k, v in read_final(base, 'leaf', dataset, device).items()}
        y = batch['y'].cpu().numpy().astype(np.int64)
        n_classes = len(p.LABELS[dataset])
        if sorted(np.unique(y).tolist()) != list(range(n_classes)):
            raise ValueError((dataset, np.unique(y)))
        for seed, cells in enumerate(banks):
            model.restore(cells['000'])
            feats = torch.cat([
                model.representations(p.inputs(batch, slice(i, i + 96), device))
                for i in range(0, len(y), 96)
            ])
            for code in CODES:
                model.restore({k: v for k, v in cells[code].items() if k.startswith('head.')})
                embedding, fixed, prototype = trial_geometry(
                    model.head, feats, batch['y'], ctx[dataset])
                if prototype.shape != (n_classes, embedding.shape[1]):
                    raise ValueError((dataset, prototype.shape, embedding.shape))
                intra, inter, centers = intra_inter(embedding, y, n_classes)
                fixed_intra, fixed_inter, _ = intra_inter(fixed, y, n_classes)
                cosine = prototype_cosine(centers, prototype)
                key = f'{dataset}/s{seed}/{code}'
                payload[key + '/z'] = embedding
                payload[key + '/f'] = fixed
                payload[key + '/p'] = prototype
                rows.append((dataset, seed, code, intra, inter, fixed_intra, fixed_inter,
                             cosine, len(y), n_classes))
                print(f'{dataset} seed {seed} {NAMES[code]} intra {intra:.4f} '
                      f'inter {inter:.4f} fixed {fixed_intra:.4f}/{fixed_inter:.4f} '
                      f'cosine {cosine:.4f}', flush=True)
            del feats
        payload[f'{dataset}/y'] = y
        payload[f'{dataset}/names'] = np.asarray(p.LABELS[dataset])
        del batch
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **payload)
    return rows


def load_rows():
    with np.load(CACHE, allow_pickle=False) as saved:
        rows = []
        for dataset, _title in DATASETS:
            y = saved[f'{dataset}/y']
            n_classes = len(saved[f'{dataset}/names'])
            for seed in range(3):
                for code in CODES:
                    embedding = saved[f'{dataset}/s{seed}/{code}/z']
                    fixed = saved[f'{dataset}/s{seed}/{code}/f']
                    prototype = saved[f'{dataset}/s{seed}/{code}/p']
                    intra, inter, centers = intra_inter(embedding, y, n_classes)
                    fixed_intra, fixed_inter, _ = intra_inter(fixed, y, n_classes)
                    rows.append((
                        dataset, seed, code, intra, inter, fixed_intra, fixed_inter,
                        prototype_cosine(centers, prototype), len(y), n_classes,
                    ))
    return rows


def write_table(rows):
    path = OUT / 'semantic-geometry-leaf.csv'
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['dataset', 'seed', 'cell', 'condition', 'intra', 'inter',
                         'fixed_query_intra', 'fixed_query_inter', 'prototype_cosine',
                         'n_trials', 'n_classes'])
        for dataset, seed, code, intra, inter, fixed_intra, fixed_inter, cosine, n_trials, n_classes in rows:
            writer.writerow([
                dataset, seed, code, NAMES[code], f'{intra:.6f}', f'{inter:.6f}',
                f'{fixed_intra:.6f}', f'{fixed_inter:.6f}', f'{cosine:.6f}',
                n_trials, n_classes,
            ])
    return path


def subsample(y, n_classes, limit, rng):
    chosen = []
    for label in range(n_classes):
        pool = np.flatnonzero(y == label)
        take = pool if len(pool) <= limit else rng.choice(pool, limit, replace=False)
        chosen.append(np.sort(take))
    return np.sort(np.concatenate(chosen))


def project(embedding, prototype, cache):
    token = embedding.tobytes()
    if token not in cache:
        mapper = umap.UMAP(
            n_neighbors=15, min_dist=0.1, n_components=2, metric='euclidean',
            random_state=0,
        )
        coords = mapper.fit_transform(embedding)
        cache[token] = (mapper, coords)
    mapper, coords = cache[token]
    return coords, mapper.transform(prototype)


def kde_contour(ax, coords, color):
    if len(coords) < 8:
        return
    try:
        density = gaussian_kde(coords.T)
    except np.linalg.LinAlgError:
        return
    pad = 0.4
    xmin, xmax = coords[:, 0].min() - pad, coords[:, 0].max() + pad
    ymin, ymax = coords[:, 1].min() - pad, coords[:, 1].max() + pad
    grid_x, grid_y = np.meshgrid(
        np.linspace(xmin, xmax, 80), np.linspace(ymin, ymax, 80)
    )
    values = density(np.vstack([grid_x.ravel(), grid_y.ravel()])).reshape(grid_x.shape)
    ax.contour(grid_x, grid_y, values, levels=4, colors=color, linewidths=0.6, alpha=0.9)


def draw(rows):
    saved = np.load(CACHE, allow_pickle=False)
    fig = plt.figure(figsize=(11.4, 6.8))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.05, 3.15], wspace=0.22, hspace=0.32)
    ax_intra = fig.add_subplot(grid[0, 0])
    ax_inter = fig.add_subplot(grid[1, 0])
    panels = grid[0:2, 1].subgridspec(3, 3, wspace=0.16, hspace=0.32)
    lookup = {(dataset, seed, code): (intra, inter) for dataset, seed, code, intra, inter, *_rest in rows}
    x = np.arange(len(DATASETS))
    width = 0.24
    for ax, metric, ylabel, letter in (
        (ax_intra, 0, 'Intra-class variance', 'A'),
        (ax_inter, 1, 'Inter-class distance', 'B'),
    ):
        for index, code in enumerate(CODES):
            means, errors = [], []
            for dataset, _title in DATASETS:
                values = [lookup[dataset, seed, code][metric] for seed in range(3)]
                means.append(float(np.mean(values)))
                errors.append(float(np.std(values, ddof=1)))
            ax.bar(
                x + (index - 1) * width, means, width, yerr=errors, capsize=2,
                color=COND_COLORS[code], label=NAMES[code],
                error_kw={'elinewidth': 0.8, 'capthick': 0.8},
            )
        ax.set_xticks(x, [title for _key, title in DATASETS], fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.text(-0.18, 1.04, letter, transform=ax.transAxes, fontsize=12, fontweight='bold')
    ax_intra.legend(frameon=False, fontsize=7, loc='upper right')

    rng = np.random.default_rng(0)
    projections = {}
    for row, (dataset, title) in enumerate(DATASETS):
        y = saved[f'{dataset}/y']
        label_names = [str(item) for item in saved[f'{dataset}/names']]
        chosen = subsample(y, len(label_names), PER_CLASS, rng)
        for col, code in enumerate(CODES):
            ax = fig.add_subplot(panels[row, col])
            embedding = saved[f'{dataset}/s0/{code}/z'][chosen]
            prototype = saved[f'{dataset}/s0/{code}/p']
            coords, proto_xy = project(embedding, prototype, projections)
            labels = y[chosen]
            for label, name in enumerate(label_names):
                mask = labels == label
                color = CLASS_COLORS[label]
                ax.scatter(
                    coords[mask, 0], coords[mask, 1], s=6, c=color, alpha=0.35,
                    linewidths=0, rasterized=True,
                )
                kde_contour(ax, coords[mask], color)
                ax.scatter(
                    proto_xy[label, 0], proto_xy[label, 1], s=90, marker='*',
                    c=color, edgecolors='black', linewidths=0.4, zorder=4, label=name,
                )
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(NAMES[code], fontsize=9)
            if col == 0:
                ax.set_ylabel(title, fontsize=8)
            if col == 2:
                ax.legend(frameon=False, fontsize=5.5, loc='upper right', markerscale=0.8,
                          handletextpad=0.2, borderpad=0.1)
    fig.text(0.735, 0.965, 'C', fontsize=12, fontweight='bold')
    png = OUT / 'semantic-geometry-leaf.png'
    pdf = png.with_suffix('.pdf')
    fig.savefig(png, dpi=200, bbox_inches='tight')
    fig.savefig(pdf, bbox_inches='tight')
    plt.close(fig)
    return png, pdf


def main():
    if CACHE.exists() and '--recompute' not in sys.argv:
        rows = load_rows()
    else:
        rows = collect(p.device_setup())
    table = write_table(rows)
    png, pdf = draw(rows)
    print(table)
    print(png)
    print(pdf)


if __name__ == '__main__':
    main()
