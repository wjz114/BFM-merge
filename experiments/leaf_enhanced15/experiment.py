"""Independent single-branch LEAF experiment using the released GAST fitting routine."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
DUAL = HERE.parent / 'gast_dual15'
ENH = HERE.parents[3] / 'LEAF_Enhanced'
OUT = HERE / 'outputs'
sys.path[:0] = [str(DUAL), str(ENH)]
from model import Tower as EnhancedTower
import engine as e
from data import SOURCE, EXPERT, TASKS, dump, sha
from features import forward_mid10
from integration import merge
from leaf_top import TopTowerLoRA

Original = e.Model


def transfer(base):
    cfg = yaml.safe_load((ENH / 'configs/config.yaml').read_text())['model']
    cfg['max_seq_len'] = base.config.max_seq_len
    enhanced = EnhancedTower(cfg)
    src = base.state_dict()
    mapped = {}
    for name in enhanced.state_dict():
        if name.startswith('in_proj.'):
            key = name.replace('in_proj.', 'next_inProj.')
        elif name.startswith(('layers.', 'norm.')):
            key = 'next_transformer.' + name.replace('.ff.0.', '.linear1.').replace('.ff.3.', '.linear2.')
        else:
            key = name
        mapped[name] = src[key]
    enhanced.load_state_dict(mapped, strict=True)
    return enhanced.eval().requires_grad_(False)


def causal_mid(base, x):
    tokens = base.tokenizer(x)
    n = tokens.shape[1]
    h = base.in_proj(tokens) + base.pos_embedding[:, :n]
    mask = base.causal_mask[:n, :n]
    for block in base.layers[:10]:
        h = block(h, attn_mask=mask, is_causal=True)
    return h


class SingleTop(TopTowerLoRA):
    def __init__(self, base, rank):
        # Preserve RNG consumption for identical initial head and causal adapters.
        super().__init__(base, rank=rank, alpha=max(rank, 1))
        del self.mask_layers, self.mask_norm_w, self.mask_norm_b

    def forward(self, mid):
        h = mid.float()
        mask = self.causal_mask[:h.shape[1], :h.shape[1]]
        for block in self.next_layers:
            h = block(h, attn_mask=mask)
        return F.layer_norm(h, (h.shape[-1],), self.next_norm_w, self.next_norm_b)


class SingleModel(Original):
    def __init__(self, track, base, rank):
        torch.nn.Module.__init__(self)
        assert track == 'leaf'
        self.track = track
        self.top = SingleTop(base, rank)
        self.head = e.SpectralEvidence()


def setup(mode, device):
    base = e.backbone('leaf')
    prefix = transfer(base) if mode == 'single' else base
    return base.to(device).eval(), prefix.to(device).eval()


@torch.no_grad()
def verify(base, prefix, device):
    torch.manual_seed(593)
    model = SingleModel('leaf', base, 16).to(device).eval()
    torch.manual_seed(593)
    ref = Original('leaf', base, 16).to(device).eval()
    assert all(torch.equal(v, ref.state_dict()[k]) for k, v in model.state_dict().items())
    errors = {}
    for size in [800, 2000]:
        x = torch.randn(3, 65, size, device=device)
        y = model.top(causal_mid(prefix, x))
        err = [float((y - z).abs().max()) for z in (prefix(x), base(x)[:, size//100:])]
        assert max(err) < 1e-4, err
        errors[size] = err
    return errors


def dest(mode, seed, role):
    return OUT / mode / f'seed{seed}' / f'{role}.pt'


def load(mode, seed, role):
    path = dest(mode, seed, role) if mode == 'single' else DUAL/'outputs/fit/leaf'/f'seed{seed}'/f'{role}.pt'
    assert sha(path) == json.loads(path.with_suffix('.json').read_text())['sha256']
    return torch.load(path, map_location='cpu', weights_only=True)


def fit(mode, seeds, device):
    base, prefix = setup(mode, device)
    if mode == 'single':
        torch.backends.cudnn.allow_tf32 = False
        errors = verify(base, prefix, device)
        print('zero-adapter parity', errors)
    else:
        errors = e.parity('leaf', base, device)
    # Redirect only the current process. The sealed engine and its outputs stay untouched.
    e.Model = SingleModel if mode == 'single' else Original
    e.forward_mid10 = causal_mid if mode == 'single' else forward_mid10
    e.dest = lambda track, seed, role: dest(mode, seed, role)
    tasks = SOURCE + EXPERT
    ctx = e.contexts(tasks, device)
    batches = {}
    torch.cuda.synchronize()
    start = time.perf_counter()
    for name in tasks:
        for split in ('train', 'val'):
            batch = e.read_batch(prefix, 'leaf', name, split, device)
            batches[name, split] = {k: v.to(device) if k != 'y' else v for k,v in batch.items()}
        print(mode, 'prepared', name)
    torch.cuda.synchronize()
    cache = time.perf_counter() - start
    print('cache seconds', cache)
    for seed in seeds:
        record = dict(cache_seconds=cache, parity=errors, gpu=torch.cuda.get_device_name(),
                      torch_version=str(torch.__version__), code=sha(Path(__file__)),
                      protocol=sha(HERE/'PROTOCOL.md'), enhanced=sha(ENH/'model.py'),
                      original=sha(DUAL/'engine.py'), seconds={})
        target = OUT / mode / f'seed{seed}' / 'timing.json'
        if target.exists():
            assert json.loads(target.read_text())['code'] == record['code']
            continue
        for role in ['source', *EXPERT]:
            path = dest(mode, seed, role)
            already = path.with_suffix('.json').exists()
            torch.cuda.synchronize()
            start = time.perf_counter()
            e.fit('leaf', seed, role, base, batches, ctx, device)
            torch.cuda.synchronize()
            record['seconds'][role] = None if already else time.perf_counter() - start
        dump(target, record)
        print(record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['single','dual'])
    parser.add_argument('seeds', nargs='+', type=int, choices=range(3))
    args = parser.parse_args()
    fit(args.mode, args.seeds, e.device_setup())
