import torch
from data import Tower
def forward_mid10(tower: Tower, x: torch.Tensor, split_layer: int = 10):
    tokens = tower.tokenizer(x)
    _, n_win, _ = tokens.shape
    hs = tower.mask_inProj(tokens) + tower.pos_embedding[:, :n_win]
    for layer in tower.mask_transformer.layers[:split_layer]:
        hs = layer(hs, src_mask=None)

    ht = tower.next_inProj(tokens) + tower.pos_embedding[:, :n_win]
    cmask = tower.causal_mask[:n_win, :n_win]
    for layer in tower.next_transformer.layers[:split_layer]:
        ht = layer(ht, src_mask=cmask)

    return torch.cat([hs, ht], dim=1)  # (B, 2*N, 256)


@torch.inference_mode()
def forward_top2_check(tower: Tower, mid: torch.Tensor, split_layer: int = 10):
    two_n = mid.shape[1]
    n_win = two_n // 2
    hs, ht = mid[:, :n_win], mid[:, n_win:]
    for layer in tower.mask_transformer.layers[split_layer:]:
        hs = layer(hs, src_mask=None)
    hs = tower.mask_transformer.norm(hs)

    cmask = tower.causal_mask[:n_win, :n_win]
    for layer in tower.next_transformer.layers[split_layer:]:
        ht = layer(ht, src_mask=cmask)
    ht = tower.next_transformer.norm(ht)
    return torch.cat([hs, ht], dim=1)


