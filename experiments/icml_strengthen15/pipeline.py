"""Locked pre-registered execution pipeline for `icml_strengthen15`:
  1) `fit-reve`  : Fit 3-seed NeurIPS 2025 `REVE-base` (69.2M, native zero-FFT) on `train`/`val`.
  2) `sketch`    : Collect privacy-safe rank-32 centered covariance sketches on `train` for `leaf`, `cb`, `reve`.
  3) `eval-dev`  : Seal `reve` banks & `gast_cov` states (verifying `max_order_diff == 0`) and evaluate `val` (`dev`).
  4) `seal`      : Verify unit tests, `gast_dual15` integrity, and write `release_strengthen.json` (must commit before final).
  5) `eval-final`: Verify committed `release_strengthen.json` and run atomic one-shot `final` inference.
  6) `report`    : Summarize 3-seed `mean ± SD (ddof=1)` tables (`dev` and `final`) into `results/summary.json` & `README.md`.
"""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import h5py
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DUAL = HERE.parent / 'gast_dual15'
ROOT = HERE.parents[1]
if str(DUAL) not in sys.path:
    sys.path.insert(0, str(DUAL))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from banks import store_state
from cb_top import CBRAMOD_CKPT
from cov_gast import collect_centered_sketches, merge_gast_cov, sketch_nbytes
from data import BLIND, CASE, CKPT, DATA, EXPERT, IV, LABELS, OOD, SOURCE, TASKS, dump, get_blocks, parts, row_sha, sha
from engine import Model as DualModel, backbone as dual_backbone, cb_mid, dest as dual_dest, device_setup, inputs, score
from features import forward_mid10
from head import contexts, metrics
from integration import METHODS, merge as iso_merge
from release import verify_release as verify_dual15_release
from reve_top import (
    REVE_BASE_CKPT,
    REVE_POS_CKPT,
    ReveModel,
    load_pretrained_reve,
    parity_reve,
    read_reve_batch,
    reve_storage_bytes,
)
from routers import ROUTER_MODES, score_bank_routers_on_dataset
from spectrum import spectral_features

OUT = HERE / 'outputs'
RES = HERE / 'results'
LOCK = HERE / 'release_strengthen.json'
STRENGTHEN_TRACKS = ('leaf', 'cb', 'reve')
REVE_ROLES = ['source', *EXPERT, 'joint10']

_active_final = None


def require_strengthen_final(track: str, dataset: str):
    if _active_final != (track, dataset):
        raise RuntimeError('Final EEG is available only inside the released strengthen scoring unit')


@contextmanager
def claim_final(track: str, dataset: str, release_hash: str):
    global _active_final
    directory = OUT / 'final' / track
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{dataset}.claim'
    with path.open('x') as stream:
        json.dump(dict(release=release_hash, host=socket.gethostname(), pid=os.getpid()), stream)
        stream.flush()
        os.fsync(stream.fileno())
    _active_final = (track, dataset)
    try:
        yield
    finally:
        _active_final = None


@contextmanager
def exclusive_track(track: str):
    directory = OUT / 'final' / track
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'campaign.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def make_backbone(track: str):
    return load_pretrained_reve() if track == 'reve' else dual_backbone(track)


def make_model(track: str, base, rank: int):
    return ReveModel(base, rank) if track == 'reve' else DualModel(track, base, rank)


def role_dest(track: str, seed: int, role: str) -> Path:
    if track == 'reve':
        return OUT / 'fit/reve' / f'seed{seed}' / f'{role}.pt'
    return dual_dest(track, seed, role)


def sketch_dest(track: str, seed: int) -> Path:
    return OUT / 'sketches' / track / f'seed{seed}.pt'


def bank_dest(track: str, seed: int) -> Path:
    return OUT / 'banks' / track / f'seed{seed}.pt'


@torch.no_grad()
def read_strengthen_batch(base, track: str, name: str, split: str, device: torch.device) -> dict:
    if split == 'final':
        require_strengthen_final(track, name)
    if track == 'reve':
        return read_reve_batch(base, name, split, device)

    manifest = json.loads((DUAL / 'split_sha256.json').read_text())[name][split]
    ds = 'MI_HighGamma' if name == CASE else name
    total = sum(manifest['groups'].values())
    buf = {}
    offset = 0
    base = base.to(device).eval()
    with h5py.File(DATA / f'{ds}.h5') as f:
        blocks = list(get_blocks(f, name, split))
        if row_sha(blocks) != manifest:
            raise ValueError(('split changed', name, split))
        for x, y, rows, _g in blocks:
            for begin in range(0, len(rows), 64):
                idx = rows[begin:begin + 64]
                sl = slice(idx[0], idx[-1] + 1)
                eeg = torch.from_numpy(x[sl][idx - idx[0]]).to(device).float()
                target = torch.from_numpy(y[sl].reshape(-1)[idx - idx[0]].astype('int64'))
                tensors = {'y': target}
                if track == 'cb':
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        tensors['x'] = cb_mid(base, eeg).half().cpu()
                else:
                    tensors['x'] = forward_mid10(base, eeg).half().cpu()
                    tensors['spec'] = spectral_features(eeg, 200).half().cpu()
                for key, item in tensors.items():
                    if key not in buf:
                        buf[key] = torch.empty((total, *item.shape[1:]), dtype=item.dtype)
                    buf[key][offset:offset + len(idx)].copy_(item)
                offset += len(idx)
    assert offset == total and buf['y'].unique().tolist() == list(range(len(LABELS[name])))
    return buf


def fit_reve_seed(seed: int, device: torch.device):
    base = load_pretrained_reve()
    pfile = OUT / 'fit/reve/parity.json'
    if not pfile.exists():
        err = parity_reve(base, device)
        dump(pfile, dict(max_diff=err))
        print('reve parity verified', err, flush=True)

    todo = [r for r in REVE_ROLES if not role_dest('reve', seed, r).with_suffix('.json').exists()]
    if not todo:
        for r in REVE_ROLES:
            p = role_dest('reve', seed, r)
            assert sha(p) == json.loads(p.with_suffix('.json').read_text())['sha256']
        print('reve seed', seed, 'already fitted and verified', flush=True)
        return

    ctx = contexts(TASKS, device)
    needed_tasks = sorted({d for r in todo for d in (SOURCE if r == 'source' else SOURCE + EXPERT if r == 'joint10' else [r])})
    batches = {}
    for d in needed_tasks:
        for sp in ('train', 'val'):
            batches[d, sp] = read_reve_batch(base, d, sp, device)
    base.cpu()
    torch.cuda.empty_cache()

    for role in REVE_ROLES:
        path = role_dest('reve', seed, role)
        tracefile = path.with_suffix('.json')
        if tracefile.exists():
            assert sha(path) == json.loads(tracefile.read_text())['sha256']
            continue
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        tasks = SOURCE if role == 'source' else SOURCE + EXPERT if role == 'joint10' else [role]
        specialist = role not in ('source', 'joint10')
        rank = 32 if role == 'joint10' else 16
        model = ReveModel(base, rank).to(device)
        if specialist:
            model.restore(torch.load(role_dest('reve', seed, 'source'), weights_only=True, map_location='cpu'))
        groups = [
            dict(params=model.head.parameters(), lr=0.0005),
            dict(params=model.top.parameters(), lr=0.0003 if specialist else 0.0005),
        ]
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        pools = {d: [np.flatnonzero(batches[d, 'train']['y'].numpy() == j) for j in range(len(LABELS[d]))] for d in tasks}
        best = -1.0
        history = []
        for r in range(1, 385):
            model.train()
            opt.zero_grad(set_to_none=True)
            for d in tasks:
                counts = np.bincount((np.arange(48) + r) % len(pools[d]), minlength=len(pools[d]))
                idx = np.concatenate([rng.choice(pool, n) for pool, n in zip(pools[d], counts)])
                rng.shuffle(idx)
                batch = batches[d, 'train']
                lg = model(inputs(batch, idx, device), ctx[d])
                target = F.one_hot(batch['y'][idx].to(device), len(pools[d])).float()
                (F.binary_cross_entropy_with_logits(lg, target) / len(tasks)).backward()
            opt.step()
            if r in (96, 192, 384):
                vals = {d: score(model, batches[d, 'val'], ctx[d], device)['native']['bacc'] for d in tasks}
                val = float(np.mean(list(vals.values())))
                history.append(dict(round=r, validation=vals, macro=val))
                if val > best:
                    best = val
                    best_round = r
                    state = model.snapshot()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        torch.save(state, tmp)
        tmp.replace(path)
        dump(tracefile, dict(history=history, round=best_round, sha256=sha(path)))
        print('reve', seed, role, best_round, round(best, 5), flush=True)


def run_sketch(track: str, seed: int, device: torch.device):
    out_pt = sketch_dest(track, seed)
    rec_json = out_pt.with_suffix('.json')
    if rec_json.exists():
        assert sha(out_pt) == json.loads(rec_json.read_text())['sha256']
        print('sketch', track, seed, 'already verified', flush=True)
        return

    base = make_backbone(track)
    train_b = {d: read_strengthen_batch(base, track, d, 'train', device) for d in SOURCE + EXPERT}
    base.cpu()
    torch.cuda.empty_cache()

    model = make_model(track, base, 0).to(device).eval()
    roles = ['source', *EXPERT]
    sk = {}
    in_hashes = {}
    bytes_per_role = {}
    for role in roles:
        p = role_dest(track, seed, role)
        in_hashes[role] = sha(p)
        assert in_hashes[role] == json.loads(p.with_suffix('.json').read_text())['sha256']
        st = torch.load(p, map_location='cpu', weights_only=True)
        tlist = SOURCE if role == 'source' else [role]
        sk[role] = collect_centered_sketches(model, track, st, tlist, train_b, seed, device, rank=32)
        bytes_per_role[role] = sketch_nbytes(sk[role])

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pt.with_suffix('.tmp')
    torch.save(sk, tmp)
    tmp.replace(out_pt)
    dump(rec_json, dict(
        sha256=sha(out_pt),
        input_hashes=in_hashes,
        sketch_bytes_per_role=bytes_per_role,
        source_anisotropy={k: v['anisotropy'] for k, v in sk['source'].items()},
    ))
    print('sketch', track, seed, 'saved', round(np.mean(list(bytes_per_role.values())) / 1024, 1), 'KB/role', flush=True)


def build_strengthen_bank(track: str, seed: int):
    path = bank_dest(track, seed)
    rec = path.with_suffix('.json')
    if rec.exists():
        assert sha(path) == json.loads(rec.read_text())['bank_sha256']
        return

    ctx = contexts(TASKS + ([CASE] if track == 'leaf' else []), 'cpu')
    roles = REVE_ROLES if track == 'reve' else ['source', *EXPERT] + ([CASE] if track == 'leaf' else [])
    trained = {}
    in_hashes = {}
    for role in roles:
        p = role_dest(track, seed, role)
        in_hashes[role] = sha(p)
        assert in_hashes[role] == json.loads(p.with_suffix('.json').read_text())['sha256']
        trained[role] = torch.load(p, map_location='cpu', weights_only=True)

    sk_path = sketch_dest(track, seed)
    sk_hash = sha(sk_path)
    assert sk_hash == json.loads(sk_path.with_suffix('.json').read_text())['sha256']
    sketches = torch.load(sk_path, map_location='cpu', weights_only=True)

    source = trained['source']
    if track == 'reve':
        base = load_pretrained_reve()
        model_bytes, patch_bytes = reve_storage_bytes(base, source, ctx, TASKS)
    else:
        dual_rec = json.loads((DUAL / 'outputs/banks' / track / f'seed{seed}.json').read_text())
        model_bytes, patch_bytes = dual_rec['model_bytes'], dual_rec['patch_bytes']

    arrays, states, variants, order = {}, {}, {}, {}

    def register(label: str, st: dict):
        variants[label] = store_state(st, arrays, states)

    for r, st in trained.items():
        register(r, st)

    if track == 'reve':
        for k in range(1, 6):
            exps = {d: trained[d] for d in EXPERT[:k]}
            for m in METHODS:
                st = iso_merge('cb', source, exps, ctx, m)
                register(f'{m}/{k}', st)
                if k == 5:
                    rev = iso_merge('cb', source, dict(reversed(exps.items())), ctx, m)
                    diff = max(float((st[key] - rev[key]).abs().max()) for key in st)
                    order[m] = diff
                    if diff != 0:
                        raise ValueError(('reve order diff', m, diff))

    for k in range(1, 6):
        exps = {d: trained[d] for d in EXPERT[:k]}
        st_cov = merge_gast_cov(track, source, exps, sketches, ctx)
        if set(st_cov) != set(source) or not all(w.isfinite().all() for w in st_cov.values()):
            raise ValueError(('invalid gast_cov state', track, seed, k))
        register(f'gast_cov/{k}', st_cov)
        if k == 5:
            rev_cov = merge_gast_cov(track, source, dict(reversed(exps.items())), sketches, ctx)
            diff_cov = max(float((st_cov[key] - rev_cov[key]).abs().max()) for key in st_cov)
            order['gast_cov'] = diff_cov
            if diff_cov != 0:
                raise ValueError(('gast_cov order diff', track, seed, diff_cov))

    record = dict(
        states=states,
        variants=variants,
        order=order,
        model_bytes=model_bytes,
        patch_bytes=patch_bytes,
        input_hashes=in_hashes,
        sketch_sha256=sk_hash,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(dict(arrays=arrays, **record), tmp)
    tmp.replace(path)
    dump(rec, dict(bank_sha256=sha(path), **{k: record[k] for k in ('variants', 'order', 'model_bytes', 'patch_bytes', 'input_hashes', 'sketch_sha256')}))
    print('sealed strengthen bank', track, seed, 'states=', len(states), flush=True)


def wanted_single_variants(track: str, d: str) -> list[str]:
    if d == CASE:
        return []
    if track == 'reve':
        names = ['source', 'joint10', *(f'{m}/{k}' for k in range(1, 6) for m in (*METHODS, 'gast_cov'))]
        if d in EXPERT:
            names.append(d)
        return names
    return [f'gast_cov/{k}' for k in range(1, 6)]


def reconstruct_state(bank: dict, variant_name: str) -> dict:
    ident = bank['variants'][variant_name]
    ref = bank['states'][ident]
    return {k: bank['arrays'][v] for k, v in ref.items()}


@torch.inference_mode()
def evaluate_dataset_seed(model, bank: dict, batch: dict, ctx: dict, d: str, track: str, device: torch.device) -> dict:
    out = {}

    # 1. Single folded states (grouped by shared `top.*` prefix)
    s_names = wanted_single_variants(track, d)
    if s_names:
        groups = {}
        aliases = {}
        for name in s_names:
            ident = bank['variants'][name]
            aliases[name] = ident
            ref = bank['states'][ident]
            prefix = tuple(sorted((k, v) for k, v in ref.items() if not k.startswith('head.')))
            groups.setdefault(prefix, {})[ident] = ref

        y = batch['y'].to(device)
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        prompt = ctx[d]
        blind = ctx['MI_Cho2017']
        matched = d in BLIND and LABELS[d] == ['Left', 'Right']
        res_by_id = {}
        for prefix, refs in groups.items():
            model.restore({k: bank['arrays'][v] for k, v in prefix})
            feats = torch.cat([model.representations(inputs(batch_dev, slice(i, i + 96), device))
                               for i in range(0, len(y), 96)], dim=0)
            for ident, ref in refs.items():
                head = {k: bank['arrays'][v] for k, v in ref.items() if k.startswith('head.')}
                model.restore(head)
                logits = torch.cat([model.head(c, prompt) for c in feats.split(256)], dim=0)
                row = {'native': metrics(logits, y)}
                if d in BLIND:
                    if matched:
                        row['blind'] = row['native']
                    else:
                        il, ir = LABELS[d].index('Left'), LABELS[d].index('Right')
                        keep = (y == il) | (y == ir)
                        bl = torch.cat([model.head(c, blind) for c in feats[keep].split(256)], dim=0)
                        row['blind'] = metrics(bl, (y[keep] == ir).long())
                res_by_id[ident] = row
            del feats
        for name, ident in aliases.items():
            out[name] = res_by_id[ident]

    # 2. Multi-patch ID-Free Routers & 6-Model Ensemble on all 15 main tasks
    if d in TASKS:
        mem_states = [reconstruct_state(bank, 'source'), *(reconstruct_state(bank, e) for e in EXPERT)]
        mem_sets = [list(SOURCE), *([e] for e in EXPERT)]
        r_scores = score_bank_routers_on_dataset(model, mem_states, mem_sets, batch, ctx, d, device)
        for mname, row in r_scores.items():
            out[mname] = row

    # 3. Shared-vocabulary `'Left/Right/Foot'` collision router test on LEAF (`MI_BCIC_IV2a` + `HighGamma3`)
    if track == 'leaf' and d in (IV, CASE):
        col_states = [reconstruct_state(bank, 'source'), reconstruct_state(bank, IV), reconstruct_state(bank, CASE)]
        col_sets = [list(SOURCE), [IV], [CASE]]
        c_scores = score_bank_routers_on_dataset(model, col_states, col_sets, batch, ctx, d, device)
        for mname, row in c_scores.items():
            out[f'footcol/{mname}'] = {'native': row['native']}

    return out


def run_eval(track: str, split: str, device: torch.device):
    if split not in ('val', 'final'):
        raise ValueError(split)
    rel_hash = None
    if split == 'final':
        rel_hash = verify_strengthen_release()

    for s in range(3):
        build_strengthen_bank(track, s)
    banks = []
    for s in range(3):
        p = bank_dest(track, s)
        assert sha(p) == json.loads(p.with_suffix('.json').read_text())['bank_sha256']
        banks.append(torch.load(p, weights_only=True, mmap=True))

    base = make_backbone(track)
    ctx = contexts(TASKS + ([CASE] if track == 'leaf' else []), device)
    names = TASKS + ([CASE] if track == 'leaf' else [])
    model = make_model(track, base, 0).to(device).eval()

    out_path = RES / ('dev' if split == 'val' else 'final') / f'{track}.json'
    if split == 'final' and out_path.exists():
        raise FileExistsError(out_path)

    with exclusive_track(track) if split == 'final' else nullcontext():
        result = {}
        for d in names:
            shard = OUT / 'final' / track / f'{d}.json'
            if split == 'final' and shard.exists():
                saved = json.loads(shard.read_text())
                if saved['release'] != rel_hash:
                    raise RuntimeError('Shard release mismatch')
                result[d] = saved['seeds']
                continue
            with claim_final(track, d, rel_hash) if split == 'final' else nullcontext():
                batch = read_strengthen_batch(base, track, d, split, device)
                result[d] = [evaluate_dataset_seed(model, b, batch, ctx, d, track, device) for b in banks]
                if split == 'final':
                    dump(shard, dict(release=rel_hash, seeds=result[d]))
            print('strengthen', track, split, d, 'scored', flush=True)
        dump(out_path, result)


def tracked_files() -> dict:
    names = [
        *HERE.glob('*.py'),
        HERE / 'PROTOCOL.md',
        DUAL / 'split_sha256.json',
        DUAL / 'cohort_sha256.json',
        ROOT / 'tests/test_icml_strengthen15.py',
        CKPT,
        CBRAMOD_CKPT,
        REVE_BASE_CKPT,
        REVE_POS_CKPT,
        OUT / 'fit/reve/parity.json',
    ]
    for track in STRENGTHEN_TRACKS:
        names.append(RES / 'dev' / f'{track}.json')
        for s in range(3):
            names.extend([
                sketch_dest(track, s),
                sketch_dest(track, s).with_suffix('.json'),
                bank_dest(track, s),
                bank_dest(track, s).with_suffix('.json'),
            ])
            roles = REVE_ROLES if track == 'reve' else ['source', *EXPERT] + ([CASE] if track == 'leaf' else [])
            for r in roles:
                p = role_dest(track, s, r)
                names.extend([p, p.with_suffix('.json')])
    return {os.path.relpath(p, HERE): sha(p) for p in sorted(names)}


def verify_strengthen_release() -> str:
    verify_dual15_release()
    locked = subprocess.check_output(['git', 'show', 'HEAD:' + str(LOCK.relative_to(ROOT))], cwd=ROOT)
    if locked != LOCK.read_bytes():
        raise RuntimeError('Commit exact release_strengthen.json before final access')
    record = json.loads(locked)
    if tracked_files() != record['files']:
        raise RuntimeError('Strengthen released inputs differ from locked manifest')
    return sha(LOCK)


def seal_release():
    verify_dual15_release()
    subprocess.run(
        [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(ROOT / 'tests'), '-p', 'test_*.py'],
        check=True,
        env={**os.environ, 'OMP_NUM_THREADS': '2'},
    )
    assert json.loads((OUT / 'fit/reve/parity.json').read_text())['max_diff'] < 1e-4
    for track in STRENGTHEN_TRACKS:
        assert (RES / 'dev' / f'{track}.json').exists(), f'Missing dev eval for {track}'
        for s in range(3):
            rec = json.loads(bank_dest(track, s).with_suffix('.json').read_text())
            assert all(v == 0 for v in rec['order'].values())
            assert rec['bank_sha256'] == sha(bank_dest(track, s))

    code = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    tracked = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True)
    if tracked.strip():
        raise ValueError('Commit all strengthen code before sealing release_strengthen.json')
    dump(LOCK, dict(commit=code, files=tracked_files()))
    print('sealed release_strengthen.json at commit', code, flush=True)


def ms(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float) * 100.0
    return dict(
        seeds=[round(float(v), 2) for v in arr],
        mean=round(float(arr.mean()), 2),
        sd=round(float(arr.std(ddof=1)), 2) if len(arr) > 1 else 0.0,
    )


def summarize_split(split_tag: str) -> dict:
    dual_dir = DUAL / 'results' / split_tag
    str_dir = RES / split_tag
    out = {}

    for track in STRENGTHEN_TRACKS:
        sdata = json.loads((str_dir / f'{track}.json').read_text())
        ddata = None if track == 'reve' else json.loads((dual_dir / f'{track}.json').read_text())

        def get_bacc(d: str, s: int, key: str, blind: bool = False) -> float:
            bucket = 'blind' if blind else 'native'
            if key in sdata[d][s]:
                return float(sdata[d][s][key][bucket]['bacc'])
            return float(ddata[d][s][key][bucket]['bacc'])

        def agg_condition(key_fn) -> dict:
            src_s, exp_s, ten_s, ood_s, bl_s = [], [], [], [], []
            for s in range(3):
                sv = float(np.mean([get_bacc(d, s, key_fn(d)) for d in SOURCE]))
                ev = float(np.mean([get_bacc(d, s, key_fn(d)) for d in EXPERT]))
                ov = float(np.mean([get_bacc(d, s, key_fn(d)) for d in OOD]))
                bv = float(np.mean([get_bacc(d, s, key_fn(d), blind=True) for d in BLIND]))
                src_s.append(sv); exp_s.append(ev); ten_s.append(0.5 * (sv + ev)); ood_s.append(ov); bl_s.append(bv)
            return dict(ten=ms(ten_s), src=ms(src_s), exp=ms(exp_s), ood=ms(ood_s), blind_lr=ms(bl_s))

        table = {}
        table['source'] = agg_condition(lambda _d: 'source')
        table['oracle_patch'] = dict(
            ten=ms([0.5 * (np.mean([get_bacc(d, s, 'source') for d in SOURCE]) + np.mean([get_bacc(d, s, d) for d in EXPERT])) for s in range(3)]),
            src=ms([np.mean([get_bacc(d, s, 'source') for d in SOURCE]) for s in range(3)]),
            exp=ms([np.mean([get_bacc(d, s, d) for d in EXPERT]) for s in range(3)]),
            ood=ms([np.mean([get_bacc(d, s, 'source') for d in OOD]) for s in range(3)]),
            blind_lr=ms([np.mean([get_bacc(d, s, 'source', blind=True) for d in BLIND]) for s in range(3)]),
        )
        table['joint10'] = agg_condition(lambda _d: 'joint10')
        for m in (*METHODS, 'gast_cov'):
            table[m] = agg_condition(lambda _d, mm=m: f'{mm}/5')
        for rm in ROUTER_MODES:
            table[rm] = agg_condition(lambda _d, rr=rm: rr)

        # Trajectory AUC over k=0..5 for gast_mean, gast_tsv, gast_cov
        traj = {}
        for m in ('gast_mean', 'gast_tsv', 'gast_cov'):
            ks = []
            for k in range(6):
                key = 'source' if k == 0 else f'{m}/{k}'
                ks.append([0.5 * (np.mean([get_bacc(d, s, key) for d in SOURCE]) + np.mean([get_bacc(d, s, key) for d in EXPERT])) for s in range(3)])
            aucs = [float(np.trapezoid([ks[k][s] for k in range(6)], dx=1.0) / 5.0) for s in range(3)]
            traj[m] = dict(k_means=[ms(ks[k])['mean'] for k in range(6)], auc=ms(aucs))

        # Memory & sketch footprint
        b0 = json.loads(bank_dest(track, 0).with_suffix('.json').read_text())
        sk0 = json.loads(sketch_dest(track, 0).with_suffix('.json').read_text())
        single_mb = round(b0['model_bytes'] / 1e6, 2)
        bank6_mb = round((b0['model_bytes'] + 5 * b0['patch_bytes']) / 1e6, 2)
        sketch_kb = round(float(np.mean(list(sk0['sketch_bytes_per_role'].values()))) / 1024.0, 1)

        entry = dict(
            single_model_mb=single_mb,
            six_model_bank_mb=bank6_mb,
            sketch_kb_per_role=sketch_kb,
            anisotropy_seed0=sk0['source_anisotropy'],
            methods=table,
            trajectories=traj,
            causal_transport_iso=ms([(table['gast_mean']['ten']['seeds'][s] - table['no_transport']['ten']['seeds'][s]) / 100.0 for s in range(3)]),
            causal_transport_cov=ms([(table['gast_cov']['ten']['seeds'][s] - table['no_transport']['ten']['seeds'][s]) / 100.0 for s in range(3)]),
            cov_over_tsv=ms([(table['gast_cov']['ten']['seeds'][s] - table['gast_tsv']['ten']['seeds'][s]) / 100.0 for s in range(3)]),
            single_gast_cov_over_ensemble6x=ms([(table['gast_cov']['ten']['seeds'][s] - table['ensemble_6x']['ten']['seeds'][s]) / 100.0 for s in range(3)]),
            single_gast_tsv_over_ensemble6x=ms([(table['gast_tsv']['ten']['seeds'][s] - table['ensemble_6x']['ten']['seeds'][s]) / 100.0 for s in range(3)]),
        )

        if track == 'leaf':
            fc = {}
            for rm in ROUTER_MODES:
                iv_s = [float(sdata[IV][s][f'footcol/{rm}']['native']['bacc']) for s in range(3)]
                hg_s = [float(sdata[CASE][s][f'footcol/{rm}']['native']['bacc']) for s in range(3)]
                fc[rm] = dict(iv2a=ms(iv_s), highgamma3=ms(hg_s), macro=ms([0.5 * (iv_s[s] + hg_s[s]) for s in range(3)]))
            entry['foot_collision_routers'] = fc

        out[track] = entry
    return out


def build_report():
    summary = {'dev': summarize_split('dev')}
    if all((RES / 'final' / f'{t}.json').exists() for t in STRENGTHEN_TRACKS):
        summary['final'] = summarize_split('final')
    dump(RES / 'summary.json', summary)

    lines = ['# ICML Strengthening 3-Seed Results (`icml_strengthen15`)\n']
    for split_tag, sdata in summary.items():
        lines.append(f'## Split: `{split_tag.upper()}` (3-Seed Mean ± SD, ddof=1)\n')
        for track in STRENGTHEN_TRACKS:
            td = sdata[track]
            lines.append(f"### Backbone: `{track.upper()}` (Single `{td['single_model_mb']} MB` vs 6-Model Bank `{td['six_model_bank_mb']} MB`, Sketch `{td['sketch_kb_per_role']} KB/role`)\n")
            lines.append('| Method | Deploy MB | Forwards | 10-Task Macro | 5-Source | 5-Arrival | 5-OOD | 8-Blind LR |')
            lines.append('| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |')
            order_rows = [
                ('source', td['single_model_mb'], '1x'),
                ('oracle_patch', td['six_model_bank_mb'], '1x (ID)'),
                ('joint10', td['single_model_mb'], '1x'),
                ('ensemble_6x', td['six_model_bank_mb'], '6x'),
                ('router_max_prob', td['six_model_bank_mb'], '6x'),
                ('router_max_margin', td['six_model_bank_mb'], '6x'),
                ('router_min_entropy', td['six_model_bank_mb'], '6x'),
                ('router_prompt_sim', td['six_model_bank_mb'], '1x'),
                ('arithmetic', td['single_model_mb'], '1x'),
                ('ties', td['single_model_mb'], '1x'),
                ('dare_ties', td['single_model_mb'], '1x'),
                ('tsv_global', td['single_model_mb'], '1x'),
                ('blockwise', td['single_model_mb'], '1x'),
                ('naive', td['single_model_mb'], '1x'),
                ('no_transport', td['single_model_mb'], '1x'),
                ('gast_mean', td['single_model_mb'], '1x'),
                ('gast_tsv', td['single_model_mb'], '1x'),
                ('gast_cov', td['single_model_mb'], '1x'),
                ('gast_task_id', td['single_model_mb'], '1x'),
                ('gast_shuffle', td['single_model_mb'], '1x'),
                ('gast_manual', td['single_model_mb'], '1x'),
            ]
            for key, mb, fw in order_rows:
                m = td['methods'][key]
                lines.append(
                    f"| `{key}` | `{mb}` | `{fw}` | `{m['ten']['mean']:.2f} ± {m['ten']['sd']:.2f}%` | "
                    f"`{m['src']['mean']:.2f} ± {m['src']['sd']:.2f}%` | `{m['exp']['mean']:.2f} ± {m['exp']['sd']:.2f}%` | "
                    f"`{m['ood']['mean']:.2f} ± {m['ood']['sd']:.2f}%` | `{m['blind_lr']['mean']:.2f} ± {m['blind_lr']['sd']:.2f}%` |"
                )
            lines.append(
                f"\n- **Causal Deltas (`{track}`)**: `Iso Transport` = `{td['causal_transport_iso']['mean']:+.2f} ± {td['causal_transport_iso']['sd']:.2f} pp` | "
                f"`Cov Transport (GAST-Cov - no_transport)` = `{td['causal_transport_cov']['mean']:+.2f} ± {td['causal_transport_cov']['sd']:.2f} pp` | "
                f"`GAST-Cov - GAST-TSV` = `{td['cov_over_tsv']['mean']:+.2f} ± {td['cov_over_tsv']['sd']:.2f} pp` | "
                f"`Single GAST-Cov - 6x Ensemble` = `{td['single_gast_cov_over_ensemble6x']['mean']:+.2f} ± {td['single_gast_cov_over_ensemble6x']['sd']:.2f} pp`\n"
            )
    (HERE / 'README.md').write_text('\n'.join(lines) + '\n')
    print('wrote summary.json and README.md', flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)

    p_fit = sub.add_parser('fit-reve')
    p_fit.add_argument('--seeds', type=int, nargs='+', choices=range(3), required=True)

    p_sk = sub.add_parser('sketch')
    p_sk.add_argument('--tracks', nargs='+', choices=STRENGTHEN_TRACKS, required=True)
    p_sk.add_argument('--seeds', type=int, nargs='+', choices=range(3), required=True)

    p_ed = sub.add_parser('eval-dev')
    p_ed.add_argument('--tracks', nargs='+', choices=STRENGTHEN_TRACKS, required=True)

    sub.add_parser('seal')

    p_ef = sub.add_parser('eval-final')
    p_ef.add_argument('--tracks', nargs='+', choices=STRENGTHEN_TRACKS, required=True)

    sub.add_parser('report')

    args = p.parse_args()
    if args.cmd == 'seal':
        seal_release()
        return
    if args.cmd == 'report':
        build_report()
        return

    device = device_setup()
    if args.cmd == 'fit-reve':
        for s in args.seeds:
            fit_reve_seed(s, device)
    elif args.cmd == 'sketch':
        for t in args.tracks:
            for s in args.seeds:
                run_sketch(t, s, device)
    elif args.cmd == 'eval-dev':
        for t in args.tracks:
            run_eval(t, 'val', device)
    elif args.cmd == 'eval-final':
        for t in args.tracks:
            run_eval(t, 'final', device)


if __name__ == '__main__':
    main()
