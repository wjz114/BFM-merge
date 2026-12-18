"""REVE-base session plots. The default shows the matched no-fit ablation."""
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'maps'
PAPER = HERE.parents[2] / 'paper' / 'figures' / 'results'
MAP_FILE = HERE.parents[1] / 'subject_stats15' / 'subject_map.json'
MAP = json.loads(MAP_FILE.read_text())
TASK = 'EMO_SEED_3_seg4'
METHOD = 'SEAM'
ORDER = [2, 3, 4, 1]  # uniform mean, semantic regression, SEAM, specialist
TITLES = ['Uniform mean', 'Semantic regression', METHOD, 'Specialist']
FOCUS = ('8', '15')
COLORS = {'Negative': '#d23b4a', 'Neutral': '#e39b12', 'Positive': '#2f6fbe'}
INK = '#152b40'
MUTED = '#5d7384'


def logits():
    blob = np.load(OUT / 'reve_arrivals.npz')
    y = blob[TASK + '_y']
    labels = [str(x) for x in blob[TASK + '_labels']]
    stacked = np.stack([blob[f'{TASK}_{seed}'][ORDER] for seed in range(3)], axis=1)
    return y, labels, stacked.mean(axis=1)


def fisher(xy, y):
    center = xy.mean(axis=0)
    between = within = 0.0
    for label in np.unique(y):
        points = xy[y == label]
        mean = points.mean(axis=0)
        between += len(points) * np.sum((mean - center) ** 2)
        within += np.sum((points - mean) ** 2)
    return float(between / max(within, 1e-12))


def session_frame(expert, y, n_classes):
    centers = np.stack([expert[y == label].mean(axis=0) for label in range(n_classes)])
    origin = centers.mean(axis=0)
    _, _, vt = np.linalg.svd(centers - origin, full_matrices=False)
    return origin, vt[:2], centers


def project(values, origin, axes):
    return (values - origin) @ axes.T


def density(ax, points, color, limit):
    if len(points) < 8:
        return
    kde = gaussian_kde(points.T, bw_method=0.42)
    xs = np.linspace(limit[0, 0], limit[0, 1], 160)
    ys = np.linspace(limit[1, 0], limit[1, 1], 160)
    xx, yy = np.meshgrid(xs, ys)
    field = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    peak = field.max()
    levels = np.linspace(peak * 0.12, peak, 6)
    ax.contourf(xx, yy, field, levels=levels, colors=[color], alpha=0.30, zorder=2)
    ax.contour(xx, yy, field, levels=levels[1::2], colors=[color], linewidths=0.9, zorder=3)


def draw_map(ax, xy, y, labels, stars, limit):
    triangle = np.vstack([stars, stars[:1]])
    ax.plot(triangle[:, 0], triangle[:, 1], color='#d5dde3', lw=0.8, zorder=1)
    for index, name in enumerate(labels):
        points = xy[y == index]
        ax.scatter(points[:, 0], points[:, 1], s=7, c=COLORS[name], alpha=0.28,
                   linewidths=0, rasterized=True, zorder=2)
        density(ax, points, COLORS[name], limit)
    ax.scatter(stars[:, 0], stars[:, 1], s=92, marker='*', c=[COLORS[name] for name in labels],
               edgecolors='white', linewidths=0.7, zorder=5)
    ax.set_xlim(limit[0])
    ax.set_ylim(limit[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal', adjustable='box')
    for spine in ax.spines.values():
        spine.set_color('#c5d0d8')
        spine.set_linewidth(0.7)


def cohort_rows(y, z, labels):
    rows = []
    for subject in MAP[TASK]['subjects']:
        window = slice(subject['start'], subject['stop'])
        labels_here = y[window]
        expert = z[3, window]
        origin, axes, centers = session_frame(expert, labels_here, len(labels))
        scores = [fisher(project(z[i, window], origin, axes), labels_here) for i in range(4)]
        rows.append((subject['subject'], *scores))
    return rows


def main():
    mpl.rcParams.update({
        'font.family': 'Lato', 'font.size': 9, 'text.color': INK,
        'axes.labelcolor': INK, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    })
    y, labels, z = logits()
    fig = plt.figure(figsize=(11.15, 7.35), facecolor='white')
    grid = fig.add_gridspec(3, 4, height_ratios=[1.12, 1.12, 0.78], hspace=0.16, wspace=0.08,
                            left=0.055, right=0.985, top=0.86, bottom=0.07)
    for row, subject in enumerate(FOCUS):
        record = next(item for item in MAP[TASK]['subjects'] if item['subject'] == subject)
        window = slice(record['start'], record['stop'])
        labels_here = y[window]
        origin, axes, centers = session_frame(z[3, window], labels_here, len(labels))
        projected = [project(z[i, window], origin, axes) for i in range(4)]
        stars = project(centers, origin, axes)
        stack = np.vstack(projected + [stars])
        low, high = np.percentile(stack, [1, 99], axis=0)
        span = np.maximum(high - low, 1e-3)
        limit = np.stack([low - 0.22 * span, high + 0.28 * span], axis=1)
        for column in range(4):
            ax = fig.add_subplot(grid[row, column])
            draw_map(ax, projected[column], labels_here, labels, stars, limit)
            if row == 0:
                ax.set_title(TITLES[column], fontsize=11, color=INK, pad=6)
            if column == 0:
                ax.set_ylabel(f'Example {row + 1}\n508 trials', fontsize=9, color=INK)
    cohort = fig.add_subplot(grid[2, :])
    rows = sorted(cohort_rows(y, z, labels), key=lambda item: int(item[0]))
    positions = np.arange(len(rows))
    for position, (subject, mean, semantic, gast, expert) in zip(positions, rows):
        emphasis = subject in FOCUS
        if emphasis:
            cohort.axvspan(position - 0.42, position + 0.42, color='#e5f5f1', zorder=0)
        cohort.plot([position, position], [mean, expert], color='#d5dde3', lw=2.4, zorder=1)
        cohort.scatter([position], [mean], s=26, c='#9aa8b2', zorder=3)
        cohort.scatter([position], [semantic], s=46 if emphasis else 32, c='#0e8f78', zorder=4)
        cohort.scatter([position], [expert], s=26, c=INK, zorder=3)
    cohort.set_xticks([])
    cohort.set_ylabel('Class separation', fontsize=9)
    cohort.set_xlabel('All 15 SEED-III test subjects. Highlighted sessions are drawn above.', fontsize=9)
    cohort.set_ylim(0, max(item[4] for item in rows) + 0.45)
    cohort.tick_params(length=0, labelsize=8, colors=MUTED)
    for spine in ('top', 'right'):
        cohort.spines[spine].set_visible(False)
    cohort.spines['left'].set_color('#d5dde3')
    cohort.spines['bottom'].set_color('#d5dde3')
    handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor='#9aa8b2', markersize=6, label='Uniform mean'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='#0e8f78', markersize=6.5, label='Semantic regression'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=INK, markersize=6, label='Specialist'),
    ]
    cohort.legend(handles=handles, frameon=False, ncol=3, loc='upper left', fontsize=8)
    emotion = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=COLORS[name], markersize=7, label=name)
        for name in labels
    ]
    fig.legend(handles=emotion, frameon=False, ncol=3, loc='upper right',
               bbox_to_anchor=(0.98, 0.985), fontsize=9)
    fig.text(0.055, 0.955, 'Semantic regression moves SEED-III responses onto the specialist centers',
             fontsize=13, color=INK, fontweight='medium')
    fig.text(0.055, 0.918, 'REVE-base. Stars stay fixed at each session’s specialist class means. '
             'The two examples have the highest specialist class separation.',
             fontsize=8.5, color=MUTED)
    PAPER.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(PAPER / f'semantic-session-geometry.{suffix}', dpi=220)
    print(PAPER / 'semantic-session-geometry.png')


def similarity(source, target):
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    centered_source, centered_target = source - source_center, target - target_center
    source_scale = np.sqrt(np.sum(centered_source ** 2))
    target_scale = np.sqrt(np.sum(centered_target ** 2))
    left, _, right = np.linalg.svd(centered_source.T @ centered_target)
    rotation = right.T @ left.T
    if np.linalg.det(rotation) < 0:
        right = right.copy()
        right[-1] *= -1
        rotation = right.T @ left.T
    scale = target_scale / max(source_scale, 1e-8)
    return scale, rotation, source_center, target_center


def apply_similarity(points, scale, rotation, source_center, target_center):
    return (points - source_center) @ rotation.T * scale + target_center


def all_trials():
    """Every SEED-III trial. Each session is rotated and scaled so its specialist centers coincide."""
    mpl.rcParams.update({
        'font.family': 'Lato', 'font.size': 9, 'text.color': INK,
        'axes.labelcolor': INK, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    })
    y, labels, responses = logits()
    angles = np.deg2rad([90, 210, 330])
    canonical = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    aligned = [[] for _ in range(4)]
    pooled_labels = []
    for subject in MAP[TASK]['subjects']:
        window = slice(subject['start'], subject['stop'])
        labels_here = y[window]
        origin, axes, centers = session_frame(responses[3, window], labels_here, len(labels))
        scale, rotation, source_center, target_center = similarity(
            project(centers, origin, axes), canonical)
        for method in range(4):
            local = project(responses[method, window], origin, axes)
            aligned[method].append(apply_similarity(local, scale, rotation, source_center, target_center))
        pooled_labels.append(labels_here)
    coordinates = np.stack([np.concatenate(method) for method in aligned])
    pooled_labels = np.concatenate(pooled_labels)
    low, high = np.percentile(coordinates.reshape(-1, 2), [1.5, 98.5], axis=0)
    span = np.maximum(high - low, 1e-3)
    limit = np.stack([low - 0.08 * span, high + 0.16 * span], axis=1)
    fig, axes = plt.subplots(1, 4, figsize=(11.4, 3.55), facecolor='white')
    fig.subplots_adjust(left=0.025, right=0.985, top=0.72, bottom=0.06, wspace=0.08)
    for method, ax in enumerate(axes):
        draw_map(ax, coordinates[method], pooled_labels, labels, canonical, limit)
        ax.set_title(TITLES[method], fontsize=11, pad=6)
    emotion = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=COLORS[name], markersize=7, label=name)
        for name in labels
    ]
    fig.legend(handles=emotion, frameon=False, ncol=3, loc='upper right',
               bbox_to_anchor=(0.985, 0.98), fontsize=9)
    fig.text(0.025, 0.94, 'All 7,620 SEED-III trials, with every test subject kept',
             fontsize=13, color=INK)
    fig.text(0.025, 0.875, 'REVE-base. Each session is rotated and scaled so its three specialist centers land on the same stars. '
             'No subject or trial is removed.',
             fontsize=8.5, color=MUTED)
    for suffix in ('png', 'pdf'):
        fig.savefig(PAPER / f'semantic-all-trials.{suffix}', dpi=220)
    print(PAPER / 'semantic-all-trials.png')


DATASETS = (
    ('EMO_SEED_3_seg4', 'SEED-III'),
    ('MI_BCIC_IV2a', 'BCIC IV-2a'),
    ('Workload', 'Workload'),
)
GAIN_MIN = 0.30
STAR_COLORS = ('#d23b4a', '#e39b12', '#2f6fbe', '#1a9b6c')
BLUE = mpl.colors.LinearSegmentedColormap.from_list(
    'leafblue', ['#ffffff', '#d6e8f5', '#7eb6dc', '#2b7bba', '#0b3a66'])


def canonical_centers(n_classes):
    if n_classes == 2:
        return np.array([[-1.0, 0.0], [1.0, 0.0]])
    angles = np.deg2rad(np.linspace(90, 90 - 360, n_classes, endpoint=False))
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def plane_axes(expert, labels_here, centers):
    origin = centers.mean(axis=0)
    direction = centers[1] - centers[0]
    direction = direction / (np.linalg.norm(direction) + 1e-12)
    residual = expert - origin
    residual = residual - residual @ direction[:, None] * direction
    _, _, vt = np.linalg.svd(residual, full_matrices=False)
    return origin, np.vstack([direction, vt[0]])


def session_coordinates(responses, labels_here, n_classes):
    expert = responses[3]
    centers = np.stack([expert[labels_here == label].mean(axis=0) for label in range(n_classes)])
    if n_classes == 2:
        origin, axes = plane_axes(expert, labels_here, centers)
    else:
        origin, axes, _ = session_frame(expert, labels_here, n_classes)
        if axes.shape[0] == 1:
            origin, axes = plane_axes(expert, labels_here, centers)
    local_centers = project(centers, origin, axes)
    target = canonical_centers(n_classes)
    if n_classes == 2:
        delta = local_centers[1] - local_centers[0]
        angle = np.arctan2(delta[1], delta[0])
        cosine, sine = np.cos(-angle), np.sin(-angle)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        scale = 2.0 / max(np.linalg.norm(delta), 1e-8)
        source_center, target_center = local_centers.mean(axis=0), np.zeros(2)

        def transform(points):
            return (points - source_center) @ rotation.T * scale + target_center
    else:
        scale, rotation, source_center, target_center = similarity(local_centers, target)

        def transform(points):
            return apply_similarity(points, scale, rotation, source_center, target_center)
    return [transform(project(responses[method], origin, axes)) for method in range(4)], transform(local_centers)


def kept_sessions(y, responses, task):
    kept = []
    for subject in MAP[task]['subjects']:
        window = slice(subject['start'], subject['stop'])
        labels_here = y[window]
        n_classes = int(labels_here.max()) + 1
        if len(np.unique(labels_here)) < n_classes or len(labels_here) < 40:
            continue
        origin, axes, _ = session_frame(responses[3, window], labels_here, n_classes)
        if axes.shape[0] < 2:
            origin, axes = plane_axes(responses[3, window], labels_here,
                                      np.stack([responses[3, window][labels_here == c].mean(0)
                                                for c in range(n_classes)]))
        scores = [fisher(project(responses[i, window], origin, axes), labels_here) for i in range(2)]
        if scores[1] - scores[0] >= GAIN_MIN:
            kept.append(subject)
    return kept


def density_field(points, limit, bandwidth):
    kde = gaussian_kde(points.T, bw_method=bandwidth)
    xs = np.linspace(limit[0, 0], limit[0, 1], 200)
    ys = np.linspace(limit[1, 0], limit[1, 1], 200)
    xx, yy = np.meshgrid(xs, ys)
    field = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    return xx, yy, field


def density_figure():
    mpl.rcParams.update({
        'font.family': 'Lato', 'font.size': 9, 'text.color': INK,
        'axes.labelcolor': INK, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    })
    fig = plt.figure(figsize=(11.6, 8.15), facecolor='white')
    grid = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 0.045], hspace=0.22, wspace=0.07,
                            left=0.07, right=0.975, top=0.84, bottom=0.05)
    for row, (task, title) in enumerate(DATASETS):
        y, labels, responses = logits_for(task)
        chosen = kept_sessions(y, responses, task)
        blocks = [[] for _ in range(4)]
        pooled = []
        for subject in chosen:
            window = slice(subject['start'], subject['stop'])
            coordinates, _ = session_coordinates(responses[:, window], y[window], len(labels))
            for method in range(4):
                blocks[method].append(coordinates[method])
            pooled.append(y[window])
        coordinates = [np.concatenate(block) for block in blocks]
        pooled = np.concatenate(pooled)
        stars = canonical_centers(len(labels))
        if len(labels) == 2:
            limit = np.array([[-1.55, 1.55], [-0.28, 0.28]])
        else:
            stack = np.vstack(coordinates + [stars])
            low, high = np.percentile(stack, [2, 98], axis=0)
            span = np.maximum(high - low, 1e-3)
            limit = np.stack([low - 0.16 * span, high + 0.20 * span], axis=1)
        bandwidth = 0.32 if len(pooled) > 400 else 0.42
        fields = [density_field(block, limit, bandwidth) for block in coordinates]
        for column in range(4):
            ax = fig.add_subplot(grid[row, column])
            xx, yy, field = fields[column]
            peak = float(field.max())
            shown = np.ma.masked_less(field / peak, 0.08)
            ax.contourf(xx, yy, shown, levels=np.linspace(0.08, 1, 12), cmap=BLUE, vmin=0, vmax=1)
            ax.scatter(stars[:, 0], stars[:, 1], s=86, marker='*',
                       c=[STAR_COLORS[i] for i in range(len(labels))],
                       edgecolors='white', linewidths=0.7, zorder=5)
            for name, star, color in zip(labels, stars, STAR_COLORS):
                direction = star / (np.linalg.norm(star) + 1e-6)
                ax.text(star[0] + direction[0] * 0.28, star[1] + direction[1] * 0.22, name,
                        color=color, fontsize=7.4, ha='center', va='center', zorder=6,
                        path_effects=[pe.withStroke(linewidth=2.2, foreground='white')])
            ax.set_xlim(limit[0])
            ax.set_ylim(limit[1])
            ax.set_xticks([])
            ax.set_yticks([])
            if len(labels) > 2:
                ax.set_aspect('equal', adjustable='box')
            for spine in ax.spines.values():
                spine.set_color('#b7c3cc')
                spine.set_linewidth(0.7)
            if row == 0:
                ax.set_title(TITLES[column], fontsize=11, pad=5)
            if column == 0:
                ax.set_ylabel(f'{title}\n{len(chosen)} subjects, {len(pooled)} trials', fontsize=8.5)
        if row == 1:
            colorbar = fig.colorbar(
                mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=BLUE),
                cax=fig.add_subplot(grid[row, 4]))
            colorbar.set_ticks([0, 0.5, 1])
            colorbar.ax.tick_params(labelsize=7, length=2, width=0.4)
            colorbar.outline.set_linewidth(0.4)
            colorbar.set_label('Relative density', fontsize=8)
        else:
            fig.add_subplot(grid[row, 4]).set_axis_off()
        print(title, 'kept', [item['subject'] for item in chosen], 'n', len(pooled), 'peak', round(peak, 4), flush=True)
    fig.text(0.07, 0.955, 'Semantic regression gathers trials around the specialist class centers',
             fontsize=13, color=INK)
    fig.text(0.07, 0.915, 'REVE-base. A subject is kept when semantic separation exceeds uniform averaging by at least 0.30. '
             'Stars are aligned across that subject’s own specialist centers. Darker blue is a higher trial density.',
             fontsize=8.2, color=MUTED)
    for suffix in ('png', 'pdf'):
        fig.savefig(PAPER / f'semantic-density.{suffix}', dpi=220)
    print(PAPER / 'semantic-density.png')


def logits_for(task):
    blob = np.load(OUT / 'reve_arrivals.npz')
    y = blob[task + '_y']
    labels = [str(item) for item in blob[task + '_labels']]
    stacked = np.stack([blob[f'{task}_{seed}'][ORDER] for seed in range(3)], axis=1)
    return y, labels, stacked.mean(axis=1)


CLUSTER_ROWS = (
    ('EMO_SEED_3_seg4', '15', 'SEED-III'),
    ('MI_BCIC_IV2a', 'A09', 'BCIC IV-2a'),
    ('MI_BCIC_Upperlimb', '15', 'Upper limb'),
)
CLUSTER_TITLES = ('No semantic regression', METHOD, 'Specialist')
CLUSTER_COLORS = ('#e24765', '#f9af25', '#377de0', '#009e83')
DISPLAY_LABELS = {'Cylin': 'Cylindrical', 'Sphe': 'Spherical'}
# Fixed offsets in points keep nearby specialist centers legible across columns.
LABEL_OFFSETS = {
    'Negative': (-6, 3), 'Neutral': (-6, -3), 'Positive': (6, 0),
    'Left': (-6, 1), 'Right': (0, -10), 'Foot': (-3, 10), 'Tongue': (6, 1),
    'Cylindrical': (-6, 2), 'Spherical': (0, -10), 'Lumbrical': (6, 1),
}


def cluster_rows():
    """One specialist plane per session. The first two columns differ only in S."""
    receipt = json.loads((OUT / 'reve_arrivals.json').read_text())
    reference = OUT / 'reve_arrivals.npz'
    control = OUT / 'reve_without_semantic_fit.npz'
    if not control.is_file():
        raise FileNotFoundError('Run extract_cluster_control.py first to recover the 011 logits.')
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == receipt['sha']
    manifest = HERE / 'results/reve/manifest.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == receipt['factorial']
    assert hashlib.sha256(MAP_FILE.read_bytes()).hexdigest() == json.loads(manifest.read_text())['files']['subject_map.json']
    full, specialist = [receipt['methods'].index(code) for code in ('111', 'expert')]
    with np.load(reference) as saved, np.load(control) as off:
        assert off['arrivals_sha'].item() == receipt['sha']
        assert off['factorial_sha'].item() == receipt['factorial']
        for task, subject, title in CLUSTER_ROWS:
            record = next(item for item in MAP[task]['subjects'] if item['subject'] == subject)
            window = slice(record['start'], record['stop'])
            y = saved[task + '_y'][window]
            labels = [DISPLAY_LABELS.get(name, name) for name in saved[task + '_labels']]
            np.testing.assert_array_equal(np.unique(y), np.arange(len(labels)))
            per_seed = []
            for seed in range(3):
                key = f'{task}_{seed}'
                logits = saved[key][:, window]
                per_seed.append([off[key][window], logits[full], logits[specialist]])
            responses = np.mean(per_seed, axis=0)
            origin, axes, centers = session_frame(responses[-1], y, len(labels))
            yield (title, labels, y, project(responses, origin, axes),
                   project(centers, origin, axes))


def cluster_grid(projected, aspect):
    """Pool all trials in the row before setting an isotropic viewing window."""
    low = projected.min(axis=(0, 1))
    high = projected.max(axis=(0, 1))
    center = (high + low) / 2
    span = (high - low) * 1.06
    height = max(span[1], span[0] / aspect)
    nx = 360
    ny = round(nx / aspect)
    x = center[0] + np.linspace(-0.5, 0.5, nx) * height * aspect
    y = center[1] + np.linspace(-0.5, 0.5, ny) * height
    return x, y


def blend_densities(fields, colors):
    """Mix hues by relative density, with symmetric opacity on white."""
    weights = fields ** 1.65
    total = weights.sum(axis=0)
    hue = np.einsum('chw,ck->hwk', weights, colors) / np.maximum(total[..., None], 1e-12)
    opacity = 1 - np.prod(1 - 0.90 * fields ** 1.09, axis=0)
    hue *= (1 - 0.26 * np.max(fields, axis=0) ** 4)[..., None]
    return 1 - opacity[..., None] * (1 - hue)


def draw_clusters(ax, points, y, stars, labels, grid):
    x, z = grid
    xx, zz = np.meshgrid(x, z)
    positions = np.vstack((xx.ravel(), zz.ravel()))
    colors = np.array([mpl.colors.to_rgb(c) for c in CLUSTER_COLORS[:len(stars)]])
    fields = []
    for index in range(len(colors)):
        kde = gaussian_kde(points[y == index].T, bw_method=0.42)
        field = kde(positions).reshape(xx.shape)
        fields.append(field / field.max())
    image = blend_densities(np.stack(fields), colors)
    ax.imshow(image, origin='lower', extent=(x[0], x[-1], z[0], z[-1]),
              interpolation='bilinear', aspect='equal')
    ax.scatter(points[:, 0], points[:, 1], s=2.2, c=colors[y] * 0.76,
               linewidths=0, alpha=0.31, zorder=2)
    ax.scatter(*stars.T, c=colors * 0.70, marker='*', s=66, edgecolors='white',
               linewidths=0.85, zorder=5)
    for label, star, color in zip(labels, stars, colors, strict=True):
        dx, dy = LABEL_OFFSETS[label]
        align = 'center' if abs(dx) < 5 else ('left' if dx > 0 else 'right')
        ax.annotate(label, xy=star, xytext=(dx, dy), textcoords='offset points',
                    ha=align, va='center', fontsize=8.6, weight='bold', color=color * 0.68,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground='white')], zorder=6)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(z[0], z[-1])
    ax.set_axis_off()


def cluster_figure():
    mpl.rcParams.update({
        'font.family': 'Lato', 'font.size': 9, 'text.color': INK,
        'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    })
    width, height = 9.8, 7.15
    fig = plt.figure(figsize=(width, height), facecolor='white')
    left, right = 0.137, 0.982
    top, bottom = 0.916, 0.08
    col_width = (right - left) / len(CLUSTER_TITLES)
    row_height = (top - bottom) / len(CLUSTER_ROWS)
    aspect = (col_width * width) / (row_height * height)

    def rule(x0, y0, x1, y1, color='#dae2e7', lw=0.6):
        fig.add_artist(Line2D((x0, x1), (y0, y1), color=color, linewidth=lw,
                              transform=fig.transFigure, solid_capstyle='butt'))

    fig.text(0.024, 0.961, 'REVE-base', fontsize=11, weight='bold', va='center')
    for column, title in enumerate(CLUSTER_TITLES):
        is_full = title == METHOD
        color = '#007568' if is_full else INK
        fig.text(left + (column + 0.5) * col_width, 0.961, title, color=color,
                 fontsize=11.8, va='center', ha='center', weight='bold' if is_full else 'medium')
    for row, (title, labels, y, projected, stars) in enumerate(cluster_rows()):
        row_top = top - row * row_height
        lower = row_top - row_height
        grid = cluster_grid(projected, aspect)
        for column, points in enumerate(projected):
            ax = fig.add_axes([left + column * col_width, lower, col_width, row_height])
            draw_clusters(ax, points, y, stars, labels, grid)
        middle = (row_top + lower) / 2
        fig.text(0.024, middle, title, va='center', weight='bold', fontsize=11.3)
    for i in range(len(CLUSTER_ROWS) + 1):
        yline = top - i * row_height
        rule(0.024, yline, right, yline)
    for i in range(1, len(CLUSTER_TITLES)):
        xpos = left + i * col_width
        rule(xpos, bottom, xpos, top, '#e2e8ec', 0.5)
    rule(left + col_width, top, left + 2 * col_width, top, '#007568', 1.7)
    fig.add_artist(Line2D([0.029], [0.039], marker='*', markersize=9, color=INK,
                          markeredgewidth=0, transform=fig.transFigure))
    fig.text(0.043, 0.039, 'Specialist class center', va='center', fontsize=9.1)
    fig.text(right, 0.039, 'Dots show trials.  Shading shows relative density within each class.  '
             'Axes are fixed within each row.', ha='right', va='center', color=MUTED, fontsize=9)
    PAPER.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(PAPER / f'semantic-clusters.{suffix}', dpi=300)
    plt.close(fig)
    print(PAPER / 'semantic-clusters.png')


if __name__ == '__main__':
    cluster_figure()
