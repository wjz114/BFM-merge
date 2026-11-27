"""Native NeurIPS 2025 REVE-base (69.2M, 22 layers, 4D Continuous Fourier 3D-Coordinate Attention)
top-2 LoRA blocks and 100% pure neural semantic readout (zero external FFT/covariance features).
"""
import importlib.util
import json
from pathlib import Path
import sys
import types

import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
DUAL = HERE.parent / 'gast_dual15'
if str(DUAL) not in sys.path:
    sys.path.insert(0, str(DUAL))

from cb_top import CBraModSemanticHead
from data import CASE, DATA, LABELS, get_blocks, row_sha, sha
from leaf_top import LoRAMatrix

REVE_DIR = Path('/home/jingzhou/data/NeuroRSI/reve_assets_v1')
REVE_BASE_CKPT = REVE_DIR / 'base/model.safetensors'
REVE_POS_CKPT = REVE_DIR / 'positions/model.safetensors'
REVE_BASE_SHA256 = '8ecc650619598748286c2457f81f5c6bd12e8bb59db44f7b02af1955c44de8fe'
REVE_POS_SHA256 = '4b793820b9df0998667deb6c8ce2dbb86b38221d5165c1844bc4971941b13f13'
CH65_JSON = Path('/home/jingzhou/data/NeuroRSI/LEAF_source_snapshot/h5_handoff/configs/LEAF-ch65/LEAF-ch65.json')


def _load_pkg_module(pkg_name: str, pkg_dir: Path, mod_name: str):
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = pkg
    full = f'{pkg_name}.{mod_name}'
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, pkg_dir / f'{mod_name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


def load_pretrained_reve():
    assert sha(REVE_BASE_CKPT) == REVE_BASE_SHA256, 'REVE-base checkpoint SHA mismatch'
    assert sha(REVE_POS_CKPT) == REVE_POS_SHA256, 'RevePositionBank checkpoint SHA mismatch'

    cfg_mod = _load_pkg_module('reve_base_pkg', REVE_DIR / 'base', 'configuration_reve')
    mdl_mod = _load_pkg_module('reve_base_pkg', REVE_DIR / 'base', 'modeling_reve')
    bcfg_mod = _load_pkg_module('reve_pos_pkg', REVE_DIR / 'positions', 'configuration_bank')
    bmdl_mod = _load_pkg_module('reve_pos_pkg', REVE_DIR / 'positions', 'position_bank')

    rcfg = cfg_mod.ReveConfig.from_json_file(str(REVE_DIR / 'base/config.json'))
    reve = mdl_mod.Reve(rcfg)
    for attn, _ff in reve.transformer.layers:
        attn.use_flash = False
        attn.attend = mdl_mod.ClassicalAttention(attn.heads, use_sdpa=True)
    reve.load_state_dict(load_file(str(REVE_BASE_CKPT)), strict=True)
    reve.eval().requires_grad_(False)

    pcfg = bcfg_mod.RevePositionBankConfig.from_json_file(str(REVE_DIR / 'positions/config.json'))
    pbank = bmdl_mod.RevePositionBank(pcfg)
    pbank.load_state_dict(load_file(str(REVE_POS_CKPT)), strict=True)
    pbank.eval()

    ch65_names = json.loads(CH65_JSON.read_text())['Electrodes']
    upper_map = {name.upper(): idx for idx, name in enumerate(pbank.position_names)}
    idx_list = []
    for ch in ch65_names:
        if ch in pbank.mapping:
            idx_list.append(pbank.mapping[ch])
        elif ch.upper() in upper_map:
            idx_list.append(upper_map[ch.upper()])
        else:
            raise KeyError(f'Missing electrode in RevePositionBank: {ch}')
    assert len(idx_list) == 65
    pos65 = pbank.embedding[torch.tensor(idx_list, dtype=torch.long)].detach().float().clone()
    reve.register_buffer('ch65_pos', pos65, persistent=False)
    reve.fourier_cls = mdl_mod.FourierEmb4D
    return reve


def reve_mid20(base: nn.Module, eeg: torch.Tensor) -> torch.Tensor:
    b, c, _t = eeg.shape
    if c != 65:
        raise ValueError(eeg.shape)
    patches = eeg.unfold(dimension=2, size=base.patch_size, step=base.patch_size - base.overlap_size)
    h_num = patches.shape[2]
    pos_b = base.ch65_pos.unsqueeze(0).expand(b, -1, -1)
    pos_4d = base.fourier_cls.add_time_patch(pos_b, h_num)
    pos_embed = base.ln(base.fourier4d(pos_4d) + base.mlp4d(pos_4d))
    x = base.to_patch_embedding(patches).view(b, c * h_num, base.embed_dim) + pos_embed
    for attn, ff in base.transformer.layers[:20]:
        x = attn(x) + x
        x = ff(x) + x
    return x.view(b, c, h_num, base.embed_dim)


class LoRAReveLayer(nn.Module):
    """Exact replica of REVE Transformer block (RMSNorm + SDPA Attention + RMSNorm + GeGLU FFN) with LoRA."""
    def __init__(self, orig_pair: nn.ModuleList, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        orig_attn, orig_ff = orig_pair[0], orig_pair[1]
        self.heads = orig_attn.heads
        self.head_dim = orig_attn.to_out.in_features // self.heads
        self.attn_eps = orig_attn.norm.eps
        self.register_buffer('attn_norm_w', orig_attn.norm.weight.detach().float().clone())
        self.to_qkv = LoRAMatrix(orig_attn.to_qkv.weight, rank=rank, alpha=alpha)
        self.to_out = LoRAMatrix(orig_attn.to_out.weight, rank=rank, alpha=alpha)

        self.ff_eps = orig_ff.net[0].eps
        self.register_buffer('ff_norm_w', orig_ff.net[0].weight.detach().float().clone())
        self.ff_w1 = LoRAMatrix(orig_ff.net[1].weight, rank=rank, alpha=alpha)
        self.ff_w2 = LoRAMatrix(orig_ff.net[3].weight, rank=rank, alpha=alpha)

    @staticmethod
    def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)
        return out * w.type_as(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        h1 = self._rmsnorm(x, self.attn_norm_w, self.attn_eps)
        qkv = F.linear(h1, self.to_qkv.weight().type_as(h1))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.heads, self.head_dim).transpose(1, 2)
        ao = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, n, -1)
        x = x + F.linear(ao, self.to_out.weight().type_as(ao))

        h2 = self._rmsnorm(x, self.ff_norm_w, self.ff_eps)
        u, gates = F.linear(h2, self.ff_w1.weight().type_as(h2)).chunk(2, dim=-1)
        ff_mid = F.gelu(gates) * u
        return x + F.linear(ff_mid, self.ff_w2.weight().type_as(ff_mid))


class TopReveLoRA(nn.Module):
    def __init__(self, full_reve: nn.Module, split_layer: int = 20, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.layers = nn.ModuleList([
            LoRAReveLayer(pair, rank=rank, alpha=alpha)
            for pair in full_reve.transformer.layers[split_layer:]
        ])

    def forward(self, mid20: torch.Tensor) -> torch.Tensor:
        b, c, h, e = mid20.shape
        x = mid20.view(b, c * h, e)
        for layer in self.layers:
            x = layer(x)
        return x.view(b, c, h, e)


class ReveModel(nn.Module):
    """Matches `gast_dual15.engine.Model` interface (`representations`, `forward`, `snapshot`, `restore`)."""
    def __init__(self, base: nn.Module, rank: int):
        super().__init__()
        self.track = 'reve'
        self.top = TopReveLoRA(base, split_layer=20, rank=rank, alpha=float(max(1, rank)))
        self.head = CBraModSemanticHead(n_ch=65, d_in=1024, h=128, d_sp=32)

    def representations(self, inputs_tuple) -> torch.Tensor:
        x, _ = inputs_tuple
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = self.top(x.to(torch.bfloat16))
        return h.float()

    def forward(self, inputs_tuple, ctx) -> torch.Tensor:
        return self.head(self.representations(inputs_tuple), ctx)

    @torch.no_grad()
    def snapshot(self) -> dict:
        state = {'head.' + k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}
        for name, m in self.top.named_modules():
            if isinstance(m, LoRAMatrix):
                state['top.' + name + '.w0'] = m.weight().detach().cpu().clone()
        return state

    def restore(self, state: dict):
        mapping = self.state_dict()
        with torch.no_grad():
            for k, v in state.items():
                mapping[k].copy_(v)


@torch.inference_mode()
def parity_reve(base: nn.Module, device: torch.device) -> float:
    torch.manual_seed(593)
    base.to(device).eval()
    model = ReveModel(base, rank=16).to(device).eval()
    mid = torch.randn(2, 65, 4, 512, device=device)
    ref = mid.view(2, 260, 512)
    for attn, ff in base.transformer.layers[20:]:
        ref = attn(ref) + ref
        ref = ff(ref) + ref
    got = model.top(mid).view(2, 260, 512)
    err = float((got - ref).abs().max().item())
    if not err < 1e-4:
        raise ValueError(('zero LoRA equivalence', 'reve', err))
    return err


@torch.no_grad()
def read_reve_batch(base: nn.Module, name: str, split: str, device: torch.device) -> dict:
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
            bs = 48 if x.shape[-1] > 1000 else 64
            for begin in range(0, len(rows), bs):
                idx = rows[begin:begin + bs]
                sl = slice(idx[0], idx[-1] + 1)
                eeg = torch.from_numpy(x[sl][idx - idx[0]]).to(device).float()
                target = torch.from_numpy(y[sl].reshape(-1)[idx - idx[0]].astype('int64'))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    mid = reve_mid20(base, eeg).half().cpu()
                tensors = {'y': target, 'x': mid}
                for key, item in tensors.items():
                    if key not in buf:
                        buf[key] = torch.empty((total, *item.shape[1:]), dtype=item.dtype)
                    buf[key][offset:offset + len(idx)].copy_(item)
                offset += len(idx)
    assert offset == total and buf['y'].unique().tolist() == list(range(len(LABELS[name])))
    return buf


def reve_storage_bytes(base: nn.Module, source_state: dict, ctx: dict, tasks: list[str]) -> tuple[int, int]:
    from banks import nbytes, tensor_digest
    model = ReveModel(base, rank=0)
    prefix = {}
    for k, v in base.state_dict().items():
        if k.startswith(('to_patch_embedding.', 'fourier4d.', 'mlp4d.', 'ln.')) or (
            k.startswith('transformer.layers.') and int(k.split('.')[2]) < 20
        ):
            prefix[k] = v
    prefix['ch65_pos'] = base.ch65_pos.cpu()
    state = {**model.top.state_dict(), **{'head.' + k: v for k, v in model.head.state_dict().items()}}
    embeddings = {tensor_digest(row): row for d in tasks for row in (ctx[d][0], *ctx[d][1])}
    return nbytes(prefix) + nbytes(state) + nbytes(embeddings), nbytes(source_state)
