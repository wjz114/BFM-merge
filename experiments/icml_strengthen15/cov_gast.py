"""Proposition 1 (Anisotropic Linear Subspace Alignment) & Corollary 1 (LayerNorm Orthogonal Equivariance):
Privacy-safe rank-32 centered covariance sketches and unified zero-tuning `GAST-Cov` consolidation
across `leaf`, `cb`, and `reve`.
"""
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DUAL = HERE.parent / 'gast_dual15'
if str(DUAL) not in sys.path:
    sys.path.insert(0, str(DUAL))

from cb_top import LoRACrissCrossLayer
from data import SOURCE
from engine import inputs
from head import anchors
from integration import merge as iso_merge, relation, transport as iso_transport
from leaf_top import LoRATransformerLayer
from reve_top import LoRAReveLayer


def anisotropic_transport(merged_w: torch.Tensor, spec_w: torch.Tensor, cov_x: torch.Tensor, ridge: float = 0.02) -> torch.Tensor:
    """Closed-form minimum-MSE inter-layer transport T_t*(Cov_x) under input covariance Cov_x:
    minimizes || R_t (W_t - T_t^T W_m) Cov_x^{1/2} ||_F^2.
    """
    wm = merged_w.float()
    wt = spec_w.float()
    cx = cov_x.float()
    wm_s = wm @ cx
    gram = wm_s @ wm.T
    reg = ridge * (gram.diagonal().mean().clamp_min(1e-12))
    gram = gram + reg * torch.eye(wm.shape[0], device=wm.device, dtype=wm.dtype)
    rhs = wm_s @ wt.T
    return torch.linalg.solve(gram, rhs).to(merged_w.dtype)


def gram_merge_linear(w0: torch.Tensor, cov0: torch.Tensor, w_list: list[torch.Tensor], cov_list: list[torch.Tensor],
                      src_weight: float = 1.5, prior_reg: float = 0.12) -> torch.Tensor:
    """Closed-form covariance-weighted Gram functional merge for strictly linear layers (Top-2 LoRA)."""
    c0_n = cov0.float() / cov0.float().diag().mean().clamp_min(1e-12)
    lhs = src_weight * c0_n
    rhs = src_weight * (w0.float() @ c0_n)
    for wt, ct in zip(w_list, cov_list):
        cn = ct.float() / ct.float().diag().mean().clamp_min(1e-12)
        lhs = lhs + cn
        rhs = rhs + (wt.float() @ cn)
    scale = lhs.diag().mean().clamp_min(1e-12)
    eye = torch.eye(lhs.shape[0], device=lhs.device, dtype=lhs.dtype)
    lhs = lhs + (prior_reg * scale) * eye
    rhs = rhs + (prior_reg * scale) * w0.float()
    return torch.linalg.solve(lhs, rhs.T).T.to(w0.dtype)


def build_centered_cov(sk_entry: dict, device: torch.device, shrink: float = 0.15) -> torch.Tensor:
    c = sk_entry['factor'].to(device).float()
    tr_m = float(sk_entry['tr_mean'])
    cov = c @ c.T
    return (1.0 - shrink) * cov + shrink * tr_m * torch.eye(c.shape[0], device=device)


@torch.inference_mode()
def collect_centered_sketches(model, track: str, role_state: dict, task_list: list[str],
                              train_batches: dict, seed: int, device: torch.device, rank: int = 32) -> dict:
    """Collect privacy-safe rank-32 centered covariance sketches Cov(x) = E[(x - mu)(x - mu)^T]
    using deterministic training subsets (zero raw EEG or labels retained).
    """
    model.restore(role_state)
    model.eval()
    rng = np.random.default_rng(seed * 1009 + 17)
    captured = {}
    hooks = []

    def append_sub(key: str, tensor: torch.Tensor):
        x2 = tensor.detach().float().reshape(-1, tensor.shape[-1])
        if len(x2) > 2048:
            sel = torch.linspace(0, len(x2) - 1, 2048, device=x2.device).long()
            x2 = x2[sel]
        captured.setdefault(key, []).append(x2.cpu())

    for lname, lmod in model.top.named_modules():
        if isinstance(lmod, LoRATransformerLayer):
            def make_leaf_hook(ln):
                def _hook(mod, inp, _out):
                    x_in = inp[0].float()
                    h1 = F.layer_norm(x_in, (mod.embed_dim,), mod.norm1_w, mod.norm1_b)
                    append_sub(f'top.{ln}.in_proj.w0', h1)
                    ht = h1.transpose(0, 1)
                    sa, _ = F.multi_head_attention_forward(
                        query=ht, key=ht, value=ht, embed_dim_to_check=mod.embed_dim, num_heads=mod.num_heads,
                        in_proj_weight=mod.in_proj.weight(), in_proj_bias=mod.in_proj_bias,
                        bias_k=None, bias_v=None, add_zero_attn=False, dropout_p=0.0,
                        out_proj_weight=torch.eye(mod.embed_dim, device=ht.device),
                        out_proj_bias=torch.zeros(mod.embed_dim, device=ht.device),
                        training=False, need_weights=False,
                        attn_mask=(inp[1] if len(inp) > 1 else None), use_separate_proj_weight=False,
                    )
                    sa_raw = sa.transpose(0, 1)
                    append_sub(f'top.{ln}.out_proj.w0', sa_raw)
                    x_mid = x_in + F.linear(sa_raw, mod.out_proj.weight(), mod.out_proj_bias)
                    h2 = F.layer_norm(x_mid, (mod.embed_dim,), mod.norm2_w, mod.norm2_b)
                    append_sub(f'top.{ln}.linear1.w0', h2)
                    ff1 = F.gelu(F.linear(h2, mod.linear1.weight(), mod.linear1_bias))
                    append_sub(f'top.{ln}.linear2.w0', ff1)
                return _hook
            hooks.append(lmod.register_forward_hook(make_leaf_hook(lname)))
        elif isinstance(lmod, LoRACrissCrossLayer):
            def make_cb_hook(ln):
                def _hook(mod, inp, _out):
                    src = inp[0].float()
                    bz, ch_num, patch_num, d = src.shape
                    h1 = F.layer_norm(src, (d,), mod.norm1_w, mod.norm1_b, mod.norm2_eps)
                    xs_in = h1[:, :, :, :mod.half_d].transpose(1, 2).contiguous().view(bz * patch_num, ch_num, mod.half_d)
                    xt_in = h1[:, :, :, mod.half_d:].contiguous().view(bz * ch_num, patch_num, mod.half_d)
                    append_sub(f'top.{ln}.s_in.w0', xs_in)
                    append_sub(f'top.{ln}.t_in.w0', xt_in)
                    eye_h = torch.eye(mod.half_d, device=src.device)
                    z_h = torch.zeros(mod.half_d, device=src.device)
                    xs_raw = mod._mha(xs_in, mod.s_in.weight(), mod.s_in_b, eye_h, z_h)
                    xt_raw = mod._mha(xt_in, mod.t_in.weight(), mod.t_in_b, eye_h, z_h)
                    append_sub(f'top.{ln}.s_out.w0', xs_raw)
                    append_sub(f'top.{ln}.t_out.w0', xt_raw)
                    xs = F.linear(xs_raw, mod.s_out.weight(), mod.s_out_b).view(bz, patch_num, ch_num, mod.half_d).transpose(1, 2)
                    xt = F.linear(xt_raw, mod.t_out.weight(), mod.t_out_b).view(bz, ch_num, patch_num, mod.half_d)
                    x_mid = src + torch.cat((xs, xt), dim=3)
                    h2 = F.layer_norm(x_mid, (d,), mod.norm2_w, mod.norm2_b, mod.norm2_eps)
                    append_sub(f'top.{ln}.linear1.w0', h2)
                    ff1 = F.gelu(F.linear(h2, mod.linear1.weight(), mod.linear1_b))
                    append_sub(f'top.{ln}.linear2.w0', ff1)
                return _hook
            hooks.append(lmod.register_forward_hook(make_cb_hook(lname)))
        elif isinstance(lmod, LoRAReveLayer):
            def make_reve_hook(ln):
                def _hook(mod, inp, _out):
                    x_in = inp[0].float()
                    b, n, _ = x_in.shape
                    h1 = mod._rmsnorm(x_in, mod.attn_norm_w, mod.attn_eps)
                    append_sub(f'top.{ln}.to_qkv.w0', h1)
                    qkv = F.linear(h1, mod.to_qkv.weight().float())
                    q, k, v = qkv.chunk(3, dim=-1)
                    q = q.view(b, n, mod.heads, mod.head_dim).transpose(1, 2)
                    k = k.view(b, n, mod.heads, mod.head_dim).transpose(1, 2)
                    v = v.view(b, n, mod.heads, mod.head_dim).transpose(1, 2)
                    ao = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, n, -1)
                    append_sub(f'top.{ln}.to_out.w0', ao)
                    x_mid = x_in + F.linear(ao, mod.to_out.weight().float())
                    h2 = mod._rmsnorm(x_mid, mod.ff_norm_w, mod.ff_eps)
                    append_sub(f'top.{ln}.ff_w1.w0', h2)
                    u, gates = F.linear(h2, mod.ff_w1.weight().float()).chunk(2, dim=-1)
                    append_sub(f'top.{ln}.ff_w2.w0', F.gelu(gates) * u)
                return _hook
            hooks.append(lmod.register_forward_hook(make_reve_hook(lname)))

    b_names = ['project', 'tower_head.tokens'] if track == 'leaf' else ['tokens']
    for bname in b_names:
        sub = model.head.get_submodule(bname)
        key = f'head.{bname}.weight'
        def make_head_hook(k):
            def _hook(_mod, inp, _out):
                append_sub(k, inp[0])
            return _hook
        hooks.append(sub.register_forward_hook(make_head_hook(key)))

    dummy_ctx = (torch.zeros(768, device=device), torch.zeros(2, 768, device=device))
    for d in task_list:
        b = train_batches[d]
        n_tot = len(b['y'])
        take = min(512, n_tot)
        idx = rng.choice(n_tot, size=take, replace=False)
        for i in range(0, take, 128):
            _ = model(inputs(b, idx[i:i + 128], device), dummy_ctx)

    for h in hooks:
        h.remove()

    sketches = {}
    for k, chunks in captured.items():
        xf = torch.cat(chunks, dim=0).to(device).float()
        xc = xf - xf.mean(dim=0, keepdim=True)
        cov = (xc.T @ xc) / max(1, len(xc) - 1)
        tr_m = float(cov.diag().mean().item())
        evals, evecs = torch.linalg.eigh(cov)
        aniso = float(evals[-1].item() / max(tr_m, 1e-12))
        kk = min(rank, len(evals))
        c_fac = (evecs[:, -kk:] * evals[-kk:].clamp_min(0.0).sqrt()).half().cpu()
        sketches[k] = dict(factor=c_fac, tr_mean=tr_m, anisotropy=round(aniso, 2))
    return sketches


def sketch_nbytes(sk_dict: dict) -> int:
    total = 0
    for entry in sk_dict.values():
        f = entry['factor']
        total += f.numel() * f.element_size() + 8
    return total


@torch.no_grad()
def merge_gast_cov(track: str, base: dict, experts: dict, sketches: dict, ctx: dict) -> dict:
    """Unified Proposition 1 + LayerNorm Corollary `GAST-Cov` merge across `leaf`, `cb`, and `reve`.
    Canonicalized by sorted specialist name (`max_order_diff == 0` guaranteed).
    """
    seen = sorted(experts)
    if not seen:
        return {k: v.clone() for k, v in base.items()}

    device = ctx[SOURCE[0]][0].device
    iso_track = 'leaf' if track == 'leaf' else 'cb'
    tasks = SOURCE + seen
    n = len(seen)

    base_dev = {k: v.to(device) for k, v in base.items()}
    exp_dev = {d: {k: v.to(device) for k, v in experts[d].items()} for d in seen}
    states_dev = {**{d: base_dev for d in SOURCE}, **exp_dev}

    merged = iso_merge(iso_track, base_dev, exp_dev, ctx, 'no_transport')
    text_keys = {k for k, w in base_dev.items() if k.startswith('head.') and w.ndim == 2 and w.shape[1] == 768}

    # 1. Strictly linear Top-2 LoRA Gram merge
    for k in sorted(base_dev):
        if k.startswith('top.') and k in sketches['source']:
            c0 = build_centered_cov(sketches['source'][k], device, shrink=0.10)
            clist = [build_centered_cov(sketches[d][k], device, shrink=0.10) for d in seen]
            wlist = [exp_dev[d][k] for d in seen]
            merged[k] = gram_merge_linear(base_dev[k], c0, wlist, clist, src_weight=1.5, prior_reg=0.12)

    # 2. Interface-aware bottleneck transport (Proposition 1 + Corollary 1):
    # - Attention K/V consumers (`attend.in_proj_weight`, `attention.in_proj_weight`) act directly on linear `W x` -> Cov(x) transport!
    # - LayerNorm-mediated direct readouts (`head.bands.weight` behind LayerNorm(96); `head.spatial_readout.weight` behind LayerNorm(32)) -> scale-free iso_transport!
    if track == 'leaf':
        bot_specs = [
            ('head.project.weight', 'head.attend.in_proj_weight', 'head.bands.weight', 6, 96),
            ('head.tower_head.tokens.weight', 'head.tower_head.attention.in_proj_weight', None, 0, 128),
        ]
    else:
        bot_specs = [
            ('head.spatial_proj.weight', None, 'head.spatial_readout.weight', 65, 32),
            ('head.tokens.weight', 'head.attention.in_proj_weight', None, 0, 128),
        ]

    readout_ops = {}
    for bkey, att_key, dir_key, n_blocks, h_dim in bot_specs:
        if att_key is not None:
            c_pool = build_centered_cov(sketches['source'][bkey], device, shrink=0.15)
            c_pool = c_pool / c_pool.diag().mean().clamp_min(1e-12)
            for d in seen:
                cd = build_centered_cov(sketches[d][bkey], device, shrink=0.15)
                c_pool = c_pool + cd / cd.diag().mean().clamp_min(1e-12)
            c_pool = c_pool / (n + 1)
            ops_att = {d: anisotropic_transport(merged[bkey], states_dev[d][bkey], c_pool, ridge=0.02) for d in tasks}
            def align_att(d):
                orig = states_dev[d][att_key].float()
                return torch.cat([orig[:h_dim], orig[h_dim:] @ ops_att[d].T], dim=0)
            w0_a = align_att(SOURCE[0])
            merged[att_key] = (w0_a + sum(align_att(d) - w0_a for d in seen) / (n + 1)).to(base_dev[att_key].dtype)
        if dir_key is not None:
            ops_ln = {d: iso_transport(merged[bkey], states_dev[d][bkey]) for d in tasks}
            readout_ops[dir_key] = (ops_ln, n_blocks, h_dim)

    phys, gram = relation(tasks, ctx, 'language')
    eye = torch.eye(len(gram), device=device, dtype=gram.dtype)
    for key in sorted(text_keys):
        ys = []
        for d in tasks:
            a = anchors(ctx[d])
            raw = states_dev[d][key].float() @ a.float().T
            if key in readout_ops:
                ops, nb, hd = readout_ops[key]
                lin = raw[:nb * hd].reshape(nb, hd, -1)
                aligned = (ops[d] @ lin).reshape(nb * hd, -1)
                raw = torch.cat([aligned, raw[nb * hd:]], dim=0)
            ys.append((raw - base_dev[key].float() @ a.float().T).T)
        targets = torch.cat(ys, dim=0)
        coeff = torch.linalg.solve(gram.float() + 0.1 * eye.float(), targets)
        merged[key] = (base_dev[key].float() + coeff.T @ phys.float()).to(base_dev[key].dtype)

    return {k: v.cpu() for k, v in merged.items()}
