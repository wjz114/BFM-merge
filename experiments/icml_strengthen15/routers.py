"""ID-Free Multi-Patch Routers & 6-Model Output Ensemble vs. Single Consolidated Model."""
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DUAL = HERE.parent / 'gast_dual15'
if str(DUAL) not in sys.path:
    sys.path.insert(0, str(DUAL))

from data import BLIND, CASE, EXPERT, IV, LABELS, SOURCE
from engine import inputs
from head import anchors, metrics

ROUTER_MODES = ('ensemble_6x', 'router_max_prob', 'router_max_margin', 'router_min_entropy', 'router_prompt_sim')


def select_logits_from_bank(logits_m_n_c: torch.Tensor, mode: str, prompt_idx: int | None = None) -> torch.Tensor:
    """Given stacked bank logits `(M, N, C)`, return `(N, C)` predictions under `mode`."""
    m_cnt, n_trials, n_cls = logits_m_n_c.shape
    if mode == 'ensemble_6x':
        return logits_m_n_c.mean(dim=0)
    if mode == 'router_prompt_sim':
        assert prompt_idx is not None and 0 <= prompt_idx < m_cnt
        return logits_m_n_c[prompt_idx]

    probs = torch.sigmoid(logits_m_n_c)
    ar = torch.arange(n_trials, device=logits_m_n_c.device)
    if mode == 'router_max_prob':
        idx = probs.max(dim=-1).values.argmax(dim=0)
        return logits_m_n_c[idx, ar]
    if mode == 'router_max_margin':
        sp, _ = torch.sort(probs, dim=-1, descending=True)
        idx = (sp[..., 0] - sp[..., 1]).argmax(dim=0)
        return logits_m_n_c[idx, ar]
    if mode == 'router_min_entropy':
        pn = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ent = -(pn * pn.clamp_min(1e-8).log()).sum(dim=-1) / math.log(max(2, n_cls))
        idx = ent.argmin(dim=0)
        return logits_m_n_c[idx, ar]
    raise ValueError(mode)


def prompt_router_index(query_ctx, member_task_sets: list[list[str]], ctx_map: dict) -> int:
    """Zero-data prompt-anchor cosine similarity router: selects bank member whose training class anchors
    have highest mean max-cosine similarity to test query class anchors.
    """
    qa = F.normalize(anchors(query_ctx).float(), dim=-1)
    best_i, best_sim = 0, -1e9
    for idx, tset in enumerate(member_task_sets):
        mem_anc = F.normalize(torch.cat([anchors(ctx_map[t]).float() for t in tset], dim=0), dim=-1)
        sim = float((qa @ mem_anc.T).max(dim=-1).values.mean().item())
        if sim > best_sim + 1e-7:
            best_sim = sim
            best_i = idx
    return best_i


@torch.inference_mode()
def score_bank_routers_on_dataset(model, member_states: list[dict], member_task_sets: list[list[str]],
                                  batch: dict, ctx_map: dict, dataset_name: str, device: torch.device,
                                  modes=ROUTER_MODES) -> dict:
    """Score a multi-patch specialist bank on one dataset (`native` + optional `blind` LR)."""
    y = batch['y'].to(device)
    batch_dev = {k: v.to(device) for k, v in batch.items()}
    prompt = ctx_map[dataset_name]
    blind = ctx_map['MI_Cho2017']
    do_blind = dataset_name in BLIND
    matched = do_blind and LABELS[dataset_name] == ['Left', 'Right']

    nat_list = []
    bl_list = []
    if do_blind and not matched:
        il, ir = LABELS[dataset_name].index('Left'), LABELS[dataset_name].index('Right')
        keep = (y == il) | (y == ir)
        y_bl = (y[keep] == ir).long()

    for st in member_states:
        model.restore(st)
        feats = torch.cat([model.representations(inputs(batch_dev, slice(i, i + 96), device))
                           for i in range(0, len(y), 96)], dim=0)
        nat_list.append(torch.cat([model.head(c, prompt) for c in feats.split(256)], dim=0))
        if do_blind:
            if matched:
                bl_list.append(nat_list[-1])
            else:
                bl_list.append(torch.cat([model.head(c, blind) for c in feats[keep].split(256)], dim=0))
        del feats

    nat_stack = torch.stack(nat_list, dim=0)
    p_idx_nat = prompt_router_index(prompt, member_task_sets, ctx_map)
    if do_blind:
        bl_stack = torch.stack(bl_list, dim=0)
        p_idx_bl = prompt_router_index(blind, member_task_sets, ctx_map)

    out = {}
    for mode in modes:
        chosen_nat = select_logits_from_bank(nat_stack, mode, prompt_idx=p_idx_nat)
        row = {'native': metrics(chosen_nat, y)}
        if do_blind:
            chosen_bl = select_logits_from_bank(bl_stack, mode, prompt_idx=p_idx_bl)
            row['blind'] = row['native'] if matched else metrics(chosen_bl, y_bl)
        out[mode] = row
    return out
