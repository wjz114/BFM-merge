"""One joint UMAP per task and backbone. Class labels enter only at annotation."""
from project_maps import umap2
from plot_maps import OUT, HERE, TRACKS, digest
import argparse
import json
import numpy as np

TASKS = {
    'MI_BCIC_IV2a': ('BCIC IV-2a', ['Left', 'Right', 'Foot', 'Tongue']),
    'MI_BCIC_Upperlimb': ('Upper limb', ['Cylin', 'Sphe', 'Lumbrical']),
    'EMO_SEED_3_seg4': ('SEED-III', ['Negative', 'Neutral', 'Positive']),
    'Workload': ('Workload', ['Resting', 'Workload']),
    'ADHD_AliMotie': ('ADHD', ['Healthy', 'ADHD']),
}
ORDER = [2, 3, 4, 1]


def read(track):
    meta = json.loads((OUT/f'{track}_arrivals.json').read_text())
    path = OUT/f'{track}_arrivals.npz'
    assert meta['tasks'] == list(TASKS) and meta['methods'] == ['source','expert','000','100','111']
    assert meta['track'] == track and meta['matrices'] == 75
    assert meta['script'] == digest(HERE/'extract_arrivals.py') and meta['sha'] == digest(path)
    assert meta['factorial'] == digest(HERE/'results'/track/'manifest.json')
    with np.load(path) as f:
        for task, (_, labels) in TASKS.items():
            np.testing.assert_array_equal(f[task+'_labels'], labels)
            y = f[task+'_y']
            z = np.stack([f[f'{task}_{s}'][ORDER] for s in range(3)], axis=1)
            assert z.shape == (4, 3, len(y), len(labels)) and np.isfinite(z).all()
            yield task, y, z


def project(track):
    for task, y, z in read(track):
        target = OUT/f'{track}_{task}_joint.npz'
        sha = digest(OUT/f'{track}_arrivals.npz')
        script = digest(HERE/'project_arrivals.py')
        if target.exists():
            with np.load(target) as u:
                if str(u['sha']) == sha and str(u['script']) == script:
                    continue
        idx = (np.random.default_rng(42).choice(len(y), 1800, replace=False)
               if len(y) > 1800 else np.arange(len(y)))
        z = z[:, :, idx]
        x = (z - z.mean(-1, keepdims=True)).transpose(0, 2, 1, 3).reshape(len(idx)*4, -1)
        xy = umap2(x, 'euclidean').reshape(4, len(idx), 2)
        np.savez(target, xy=xy, idx=idx, sha=sha, script=script)
        print(track, task, xy.shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tracks', nargs='+', choices=list(TRACKS))
    for track in parser.parse_args().tracks:
        project(track)
