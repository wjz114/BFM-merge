"""Checkpoint-only operators for the validation study."""
import torch


def peer_residual(delta, peers):
    if not any(p.shape[1] for p in peers):
        return delta
    u, s, _ = torch.linalg.svd(torch.cat(peers, dim=1), full_matrices=False)
    basis = u[:, s > s[0] * max(u.shape) * torch.finfo(s.dtype).eps]
    return delta - (delta @ basis) @ basis.T


def jnsp(deltas, rank=16):
    bases = []
    for delta in deltas:
        _, s, vh = torch.linalg.svd(delta, full_matrices=False)
        keep = s[:rank] > s[0] * max(delta.shape) * torch.finfo(s.dtype).eps
        bases.append(vh[:rank][keep].T)
    return sum(peer_residual(d, bases[:i] + bases[i + 1:]) for i, d in enumerate(deltas))


def wudi(deltas, steps=300):
    """Differentiate the normalized interference loss using the input Gram matrix."""
    x = torch.stack(deltas)
    norms = x.flatten(1).norm(dim=1).square()
    x = x[norms > 0]
    if not len(x):
        return torch.zeros_like(deltas[0])
    gram = x.transpose(1, 2) @ x / norms[norms > 0, None, None]
    target = (x @ gram).sum(0)
    total = gram.sum(0)
    merged = torch.nn.Parameter(x.sum(0))
    opt = torch.optim.Adam([merged], lr=1e-5, weight_decay=0)
    with torch.no_grad():
        for _ in range(steps):
            merged.grad = 2 * (merged @ total - target)
            opt.step()
    return merged.detach()


def updates(source, experts, device):
    methods = {name: {} for name in ('ta', 'wudi', 'jnsp')}
    for key, weight in source.items():
        ds = [expert[key] - weight for expert in experts]
        methods['ta'][key] = sum(ds)
        if weight.ndim == 2 and (key.startswith('top.') or key.endswith('weight')):
            methods['wudi'][key] = wudi([d.to(device) for d in ds]).cpu()
        if weight.ndim == 2 and min(weight.shape) >= 64:
            methods['jnsp'][key] = jnsp(ds)
    return methods
