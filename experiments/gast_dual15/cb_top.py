"""Native CBraMod top blocks and neural semantic readout."""
from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import sha
from head import anchors
from leaf_top import LoRAMatrix
CBRAMOD_REPO = Path('/home/jingzhou/data/eegfm_experiments/leaf_h5_pilot_001/implementation/external/CBraMod')
CBRAMOD_CKPT = Path('/home/jingzhou/data/storage/checkpoints/huggingface/models--weighting666--CBraMod/snapshots/500543c7e30bda1b22bfd51a49301b238dee21fd/pretrained_weights.pth')
sys.path.insert(0, str(CBRAMOD_REPO))
from models import cbramod

class LoRACrissCrossLayer(nn.Module):
    """Exact replica of CBraMod Criss-Cross TransformerEncoderLayer with LoRA on spatial attn, temporal attn, and FFN."""
    def __init__(self, orig_layer: nn.Module, rank: int = 16, alpha: float = 16.0, dropout: float = 0.1):
        super().__init__()
        self.d_model = orig_layer.linear1.in_features  # 200
        self.half_d = self.d_model // 2                # 100
        self.half_heads = orig_layer.self_attn_s.num_heads  # 4
        self.dropout_p = dropout

        self.s_in = LoRAMatrix(orig_layer.self_attn_s.in_proj_weight, rank=rank, alpha=alpha)
        self.register_buffer('s_in_b', orig_layer.self_attn_s.in_proj_bias.detach().float().clone())
        self.s_out = LoRAMatrix(orig_layer.self_attn_s.out_proj.weight, rank=rank, alpha=alpha)
        self.register_buffer('s_out_b', orig_layer.self_attn_s.out_proj.bias.detach().float().clone())

        self.t_in = LoRAMatrix(orig_layer.self_attn_t.in_proj_weight, rank=rank, alpha=alpha)
        self.register_buffer('t_in_b', orig_layer.self_attn_t.in_proj_bias.detach().float().clone())
        self.t_out = LoRAMatrix(orig_layer.self_attn_t.out_proj.weight, rank=rank, alpha=alpha)
        self.register_buffer('t_out_b', orig_layer.self_attn_t.out_proj.bias.detach().float().clone())

        self.linear1 = LoRAMatrix(orig_layer.linear1.weight, rank=rank, alpha=alpha)
        self.register_buffer('linear1_b', orig_layer.linear1.bias.detach().float().clone())
        self.linear2 = LoRAMatrix(orig_layer.linear2.weight, rank=rank, alpha=alpha)
        self.register_buffer('linear2_b', orig_layer.linear2.bias.detach().float().clone())

        self.register_buffer('norm1_w', orig_layer.norm1.weight.detach().float().clone())
        self.register_buffer('norm1_b', orig_layer.norm1.bias.detach().float().clone())
        self.norm2_eps = orig_layer.norm1.eps
        self.register_buffer('norm2_w', orig_layer.norm2.weight.detach().float().clone())
        self.register_buffer('norm2_b', orig_layer.norm2.bias.detach().float().clone())

    def _mha(self, qkv_in: torch.Tensor, w_in, b_in, w_out, b_out):
        # qkv_in: (BatchSeq, SeqLen, 100) -> transpose to (SeqLen, BatchSeq, 100)
        qt = qkv_in.transpose(0, 1)
        out, _ = F.multi_head_attention_forward(
            query=qt, key=qt, value=qt,
            embed_dim_to_check=self.half_d,
            num_heads=self.half_heads,
            in_proj_weight=w_in, in_proj_bias=b_in,
            bias_k=None, bias_v=None, add_zero_attn=False,
            dropout_p=self.dropout_p if self.training else 0.0,
            out_proj_weight=w_out, out_proj_bias=b_out,
            training=self.training, need_weights=False,
            use_separate_proj_weight=False,
        )
        return out.transpose(0, 1)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        bz, ch_num, patch_num, d = src.shape
        h = F.layer_norm(src, (d,), self.norm1_w, self.norm1_b, self.norm2_eps)
        xs = h[:, :, :, :self.half_d].transpose(1, 2).contiguous().view(bz * patch_num, ch_num, self.half_d)
        xt = h[:, :, :, self.half_d:].contiguous().view(bz * ch_num, patch_num, self.half_d)

        xs = self._mha(xs, self.s_in.weight(), self.s_in_b, self.s_out.weight(), self.s_out_b)
        xs = xs.contiguous().view(bz, patch_num, ch_num, self.half_d).transpose(1, 2)

        xt = self._mha(xt, self.t_in.weight(), self.t_in_b, self.t_out.weight(), self.t_out_b)
        xt = xt.contiguous().view(bz, ch_num, patch_num, self.half_d)

        sa = torch.cat((xs, xt), dim=3)
        if self.training and self.dropout_p > 0:
            sa = F.dropout(sa, p=self.dropout_p, training=True)
        x = src + sa

        h2 = F.layer_norm(x, (d,), self.norm2_w, self.norm2_b, self.norm2_eps)
        ff = F.linear(h2, self.linear1.weight(), self.linear1_b)
        ff = F.gelu(ff)
        if self.training and self.dropout_p > 0:
            ff = F.dropout(ff, p=self.dropout_p, training=True)
        ff = F.linear(ff, self.linear2.weight(), self.linear2_b)
        if self.training and self.dropout_p > 0:
            ff = F.dropout(ff, p=self.dropout_p, training=True)
        return x + ff


class TopCBraModLoRA(nn.Module):
    def __init__(self, full_cb: nn.Module, split_layer: int = 10, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.layers = nn.ModuleList([
            LoRACrissCrossLayer(layer, rank=rank, alpha=alpha, dropout=0.1)
            for layer in full_cb.encoder.layers[split_layer:]
        ])

    def forward(self, mid10: torch.Tensor) -> torch.Tensor:
        x = mid10.float()
        for layer in self.layers:
            x = layer(x)
        return x

    @torch.no_grad()
    def fold_and_reset_(self):
        for m in self.modules():
            if isinstance(m, LoRAMatrix):
                m.fold_and_reset_()


class CBraModSemanticHead(nn.Module):
    """100% Pure Neural Semantic Head on CBraMod output (B, 65, P, 200) — ZERO external FFT!
    Uses:
      1) Electrode-wise temporal mean + log-variance summary (B, 65, 400)
      2) Attentive electrode query pooling (`tokens`: 400->128, `query`: 768->128, `attention`, `readout`: 768->256)
      3) Topographic spatial projection (`spatial_proj`: 400->32, `spatial_readout`: 768 -> 65*32=2080)
    Total parameters: ~2.03M bytes = 2.03 MB (less than half of SpectralEvidence's 4.91 MB!).
    """
    def __init__(self, n_ch: int = 65, d_in: int = 400, h: int = 128, d_sp: int = 32):
        super().__init__()
        self.n_ch = n_ch
        self.h = h
        self.d_sp = d_sp

        self.tokens = nn.Linear(d_in, h)
        self.chan_emb = nn.Parameter(torch.randn(1, n_ch, h) * 0.02)
        self.query = nn.Linear(768, h)
        self.attention = nn.MultiheadAttention(h, 4, batch_first=True)
        self.norm = nn.LayerNorm(h)
        self.readout = nn.Linear(768, h * 2, bias=False)

        self.spatial_proj = nn.Linear(d_in, d_sp)
        self.spatial_emb = nn.Parameter(torch.randn(1, n_ch, d_sp) * 0.02)
        self.spatial_readout = nn.Linear(768, n_ch * d_sp, bias=False)

    def forward(self, feats: torch.Tensor, ctx) -> torch.Tensor:
        # feats: (B, 65, P, 200)
        ch_mean = feats.mean(dim=2)
        ch_lvar = feats.var(dim=2, unbiased=False).clamp_min(1e-6).log()
        ch_in = torch.cat([ch_mean, ch_lvar], dim=-1)  # (B, 65, 400)

        a = anchors(ctx)  # (C, 768)
        t = self.tokens(ch_in) + self.chan_emb
        q = self.query(a).expand(len(t), -1, -1)
        local, weights = self.attention(q, t, t, need_weights=True)
        mean = weights @ t
        var = (weights @ t.square() - mean.square()).clamp_min(1e-6).log()
        feat_att = torch.cat([self.norm(local), F.layer_norm(var, (self.h,))], dim=-1)
        s_att = torch.einsum('bch,ch->bc', feat_att, self.readout(a)) * 2.0

        sp = F.layer_norm(self.spatial_proj(ch_in) + self.spatial_emb, (self.d_sp,)).flatten(1)  # (B, 65*32)
        s_sp = sp @ self.spatial_readout(a).T
        return s_att + s_sp


class CBraModConsolidationModel(nn.Module):
    def __init__(self, full_cb: nn.Module, use_lora: bool, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.use_lora = use_lora
        self.top_cb = TopCBraModLoRA(full_cb, split_layer=10, rank=(rank if use_lora else 0), alpha=alpha)
        self.head = CBraModSemanticHead()

    def forward(self, mid10: torch.Tensor, ctx) -> torch.Tensor:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            feats = self.top_cb(mid10)
        return self.head(feats.float(), ctx)


def load_pretrained_cbramod() -> nn.Module:
    model = cbramod.CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
    assert sha(CBRAMOD_CKPT) == "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
    sd = torch.load(CBRAMOD_CKPT, map_location='cpu', weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.proj_out = nn.Identity()
    model.eval().requires_grad_(False)
    return model


