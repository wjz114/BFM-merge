"""Stage 3 models: Top-2 Layer Tower LoRA + DualBranchNeuralHead (Pure E2E) vs SpectralEvidence Head."""
import math
from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import CKPT, DIGEST, sha, Tower, build_model_config, load_yaml
from head import anchors, SpectralEvidence

class LoRAMatrix(nn.Module):
    """Low-rank adapter around a frozen base 2D matrix W0: W = W0 + (alpha/rank) * (B @ A)."""
    def __init__(self, w0: torch.Tensor, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        d_out, d_in = w0.shape
        self.register_buffer('w0', w0.detach().float().clone())
        self.rank = rank
        self.scale = alpha / rank if rank > 0 else 0.0
        if rank > 0:
            self.lora_a = nn.Parameter(torch.empty(rank, d_in))
            self.lora_b = nn.Parameter(torch.zeros(d_out, rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.register_parameter('lora_a', None)
            self.register_parameter('lora_b', None)

    def delta_w(self) -> torch.Tensor:
        if self.rank == 0:
            return torch.zeros_like(self.w0)
        return self.scale * (self.lora_b @ self.lora_a)

    def weight(self) -> torch.Tensor:
        if self.rank == 0:
            return self.w0
        return self.w0 + self.delta_w()

    @torch.no_grad()
    def fold_and_reset_(self):
        """Fold current B @ A into frozen w0 and reset B=0, A~Kaiming (used after Source_0 training!)."""
        if self.rank > 0:
            self.w0.add_(self.delta_w())
            self.lora_b.zero_()
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))


class LoRATransformerLayer(nn.Module):
    """Exact replica of LEAF TransformerLayer with LoRA on QKV in_proj, out_proj, linear1, linear2."""
    def __init__(self, orig_layer: nn.Module, rank: int = 8, alpha: float = 16.0, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = orig_layer.self_attn.embed_dim
        self.num_heads = orig_layer.self_attn.num_heads
        self.dropout_p = dropout

        self.in_proj = LoRAMatrix(orig_layer.self_attn.in_proj_weight, rank=rank, alpha=alpha)
        self.register_buffer('in_proj_bias', orig_layer.self_attn.in_proj_bias.detach().float().clone())
        self.out_proj = LoRAMatrix(orig_layer.self_attn.out_proj.weight, rank=rank, alpha=alpha)
        self.register_buffer('out_proj_bias', orig_layer.self_attn.out_proj.bias.detach().float().clone())

        self.linear1 = LoRAMatrix(orig_layer.linear1.weight, rank=rank, alpha=alpha)
        self.register_buffer('linear1_bias', orig_layer.linear1.bias.detach().float().clone())
        self.linear2 = LoRAMatrix(orig_layer.linear2.weight, rank=rank, alpha=alpha)
        self.register_buffer('linear2_bias', orig_layer.linear2.bias.detach().float().clone())

        # Keep LayerNorms frozen at pretrained values (or optionally trainable; frozen keeps gauge invariant!)
        self.register_buffer('norm1_w', orig_layer.norm1.weight.detach().float().clone())
        self.register_buffer('norm1_b', orig_layer.norm1.bias.detach().float().clone())
        self.register_buffer('norm2_w', orig_layer.norm2.weight.detach().float().clone())
        self.register_buffer('norm2_b', orig_layer.norm2.bias.detach().float().clone())

    def forward(self, x: torch.Tensor, attn_mask=None):
        ht = F.layer_norm(x, (self.embed_dim,), self.norm1_w, self.norm1_b).transpose(0, 1)
        sa, _ = F.multi_head_attention_forward(
            query=ht, key=ht, value=ht,
            embed_dim_to_check=self.embed_dim,
            num_heads=self.num_heads,
            in_proj_weight=self.in_proj.weight(),
            in_proj_bias=self.in_proj_bias,
            bias_k=None, bias_v=None, add_zero_attn=False,
            dropout_p=self.dropout_p if self.training else 0.0,
            out_proj_weight=self.out_proj.weight(),
            out_proj_bias=self.out_proj_bias,
            training=self.training,
            need_weights=False,
            attn_mask=attn_mask,
            use_separate_proj_weight=False,
        )
        sa = sa.transpose(0, 1)
        if self.training and self.dropout_p > 0:
            sa = F.dropout(sa, p=self.dropout_p, training=True)
        x = x + sa

        h2 = F.layer_norm(x, (self.embed_dim,), self.norm2_w, self.norm2_b)
        ff = F.linear(h2, self.linear1.weight(), self.linear1_bias)
        ff = F.gelu(ff)
        if self.training and self.dropout_p > 0:
            ff = F.dropout(ff, p=self.dropout_p, training=True)
        ff = F.linear(ff, self.linear2.weight(), self.linear2_bias)
        if self.training and self.dropout_p > 0:
            ff = F.dropout(ff, p=self.dropout_p, training=True)
        return x + ff


class TopTowerLoRA(nn.Module):
    """Top (12 - split_layer) layers of mask_transformer & next_transformer with LoRA."""
    def __init__(self, tower: Tower, split_layer: int = 10, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.split_layer = split_layer
        self.mask_layers = nn.ModuleList([
            LoRATransformerLayer(layer, rank=rank, alpha=alpha, dropout=tower.config.dropout)
            for layer in tower.mask_transformer.layers[split_layer:]
        ])
        self.next_layers = nn.ModuleList([
            LoRATransformerLayer(layer, rank=rank, alpha=alpha, dropout=tower.config.dropout)
            for layer in tower.next_transformer.layers[split_layer:]
        ])
        self.register_buffer('mask_norm_w', tower.mask_transformer.norm.weight.detach().float().clone())
        self.register_buffer('mask_norm_b', tower.mask_transformer.norm.bias.detach().float().clone())
        self.register_buffer('next_norm_w', tower.next_transformer.norm.weight.detach().float().clone())
        self.register_buffer('next_norm_b', tower.next_transformer.norm.bias.detach().float().clone())
        self.register_buffer('causal_mask', tower.causal_mask.detach().float().clone())

    def forward(self, mid10: torch.Tensor) -> torch.Tensor:
        n_win = mid10.shape[1] // 2
        hs, ht = mid10[:, :n_win].float(), mid10[:, n_win:].float()
        for layer in self.mask_layers:
            hs = layer(hs, attn_mask=None)
        hs = F.layer_norm(hs, (hs.shape[-1],), self.mask_norm_w, self.mask_norm_b)

        cmask = self.causal_mask[:n_win, :n_win]
        for layer in self.next_layers:
            ht = layer(ht, attn_mask=cmask)
        ht = F.layer_norm(ht, (ht.shape[-1],), self.next_norm_w, self.next_norm_b)
        return torch.cat([hs, ht], dim=1)

    @torch.no_grad()
    def fold_and_reset_(self):
        for m in self.modules():
            if isinstance(m, LoRAMatrix):
                m.fold_and_reset_()


class DualBranchNeuralHead(nn.Module):
    """Pure end-to-end semantic head (ZERO handcrafted FFT features!).
    Fixes the earlier Evidence head's branch-blindness by aligning mask_branch (bidirectional)
    and next_branch (causal) at each time window t=0..N-1 with distinct branch projections + temporal pos_emb,
    plus attentive mean & log-variance pooling + global temporal summary readout.
    """
    def __init__(self, h: int = 160, max_win: int = 32):
        super().__init__()
        self.h = h
        # Paired dual-branch projection: [outS_t, outT_t] (512 -> h)
        self.tokens = nn.Linear(512, h)
        self.pos_emb = nn.Parameter(torch.randn(1, max_win, h) * 0.02)
        self.query = nn.Linear(768, h)
        self.attention = nn.MultiheadAttention(h, 4, batch_first=True)
        self.norm = nn.LayerNorm(h)
        # Attentive mean + log-var readout (2*h) + global pooled summary readout (2*h)
        self.readout = nn.Linear(768, h * 2, bias=False)
        self.global_readout = nn.Linear(768, h * 2, bias=False)

    def forward(self, tower_out: torch.Tensor, ctx):
        n_win = tower_out.shape[1] // 2
        paired = torch.cat([tower_out[:, :n_win], tower_out[:, n_win:]], dim=-1)  # (B, N, 512)
        t = self.tokens(paired) + self.pos_emb[:, :n_win]                         # (B, N, h)

        a = anchors(ctx)                                                          # (C, 768)
        q = self.query(a).expand(len(t), -1, -1)                                  # (B, C, h)
        local, weights = self.attention(q, t, t, need_weights=True)
        mean = weights @ t
        var = (weights @ t.square() - mean.square()).clamp_min(1e-6).log()
        feat_local = torch.cat([self.norm(local), F.layer_norm(var, (self.h,))], dim=-1)  # (B, C, 2h)
        score_local = torch.einsum('bch,ch->bc', feat_local, self.readout(a)) * 2.0

        # Global window mean + log-variance across the trial (captures steady-state & tonic task signatures)
        g_mean = t.mean(dim=1)
        g_var = t.var(dim=1, unbiased=False).clamp_min(1e-6).log()
        g_feat = torch.cat([F.layer_norm(g_mean, (self.h,)), F.layer_norm(g_var, (self.h,))], dim=-1)  # (B, 2h)
        score_global = g_feat @ self.global_readout(a).T
        return score_local + score_global


class Stage3Model(nn.Module):
    def __init__(self, tower: Tower, mode: str, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.mode = mode  # 'e2e_lora', 'spec_lora', 'spec_frozen', 'e2e_frozen'
        use_lora = mode.endswith('_lora')
        self.top_tower = TopTowerLoRA(tower, split_layer=10, rank=(rank if use_lora else 0), alpha=alpha)
        if mode.startswith('spec_'):
            self.head = SpectralEvidence()
        elif mode.startswith('e2e_'):
            self.head = DualBranchNeuralHead(h=160)
        else:
            raise ValueError(mode)

    def forward(self, mid10: torch.Tensor, spec_feat, ctx):
        tokens = self.top_tower(mid10)
        if self.mode.startswith('spec_'):
            x = torch.cat([tokens, spec_feat.float()], dim=1)
            return self.head(x, ctx)
        return self.head(tokens, ctx)


def load_pretrained_tower() -> Tower:
    assert sha(CKPT) == DIGEST
    tower = Tower(build_model_config(load_yaml()))
    tower.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True), strict=True)
    tower.eval().requires_grad_(False)
    return tower
