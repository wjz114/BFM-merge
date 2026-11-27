"""Unit tests for Proposition 1 (`anisotropic_transport`, `gram_merge_linear`),
Corollary 1 (`LayerNorm` orthogonal equivariance), exact permutation invariance of `merge_gast_cov`,
and ID-Free multi-patch router selection rules.
"""
import itertools
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/gast_dual15'))
sys.path.insert(0, str(ROOT / 'experiments/icml_strengthen15'))

from cov_gast import anisotropic_transport, gram_merge_linear, merge_gast_cov
from data import EXPERT, SOURCE
from head import contexts
from routers import select_logits_from_bank


class IcmlStrengthenTests(unittest.TestCase):
    def test_anisotropic_transport_exact_subspace_recovery(self):
        """Proposition 1: when row(W_t Sigma^{1/2}) subseteq row(W_m Sigma^{1/2}),
        anisotropic_transport recovers exact zero functional MSE under arbitrary anisotropy.
        """
        g = torch.Generator().manual_seed(42)
        wm = torch.randn(4, 10, generator=g, dtype=torch.float64)
        a_true = torch.randn(4, 4, generator=g, dtype=torch.float64)
        # Specialist differs in nullspace of Sigma_x as well as inside row(W_m)
        eig = torch.tensor([500.0, 100.0, 20.0, 5.0, 1.0, 0.2, 0.05, 0.01, 0.0, 0.0], dtype=torch.float64)
        cov_x = torch.diag(eig)
        null_noise = torch.zeros(4, 10, dtype=torch.float64)
        null_noise[:, 8:] = 50.0 * torch.randn(4, 2, generator=g, dtype=torch.float64)
        wt = a_true @ wm + null_noise

        t_cov = anisotropic_transport(wm.float(), wt.float(), cov_x.float(), ridge=1e-10).double()
        half_cov = cov_x.sqrt()
        err_cov = float(((wt - t_cov.T @ wm) @ half_cov).norm().item())
        self.assertLess(err_cov, 1e-4)

        # Isotropic transport gets corrupted by the 50x nullspace perturbation!
        t_iso = anisotropic_transport(wm.float(), wt.float(), torch.eye(10), ridge=1e-10).double()
        err_iso = float(((wt - t_iso.T @ wm) @ half_cov).norm().item())
        self.assertGreater(err_iso, 1.0)

    def test_layernorm_orthogonal_equivariance_corollary(self):
        """Corollary 1: LayerNorm commutes with orthogonal rotations preserving 1,
        but fails to commute with anisotropic diagonal rescalings.
        """
        g = torch.Generator().manual_seed(7)
        z = torch.randn(16, 8, generator=g, dtype=torch.float64)
        # Householder reflection orthogonal to the all-ones vector 1
        u = torch.tensor([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        u = u / u.norm()
        q = torch.eye(8, dtype=torch.float64) - 2.0 * torch.outer(u, u)
        lhs_orth = F.layer_norm(z @ q.T, (8,), eps=0.0)
        rhs_orth = F.layer_norm(z, (8,), eps=0.0) @ q.T
        torch.testing.assert_close(lhs_orth, rhs_orth, atol=1e-10, rtol=1e-10)

        # Non-orthogonal anisotropic scaling breaks LayerNorm commutation
        d_scale = torch.diag(torch.tensor([10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1], dtype=torch.float64))
        lhs_aniso = F.layer_norm(z @ d_scale.T, (8,), eps=0.0)
        rhs_aniso = F.layer_norm(z, (8,), eps=0.0) @ d_scale.T
        self.assertGreater(float((lhs_aniso - rhs_aniso).abs().max().item()), 0.5)

    def test_gram_merge_permutation_invariance(self):
        g = torch.Generator().manual_seed(21)
        w0 = torch.randn(6, 8, generator=g)
        c0 = torch.eye(8)
        ws = [torch.randn(6, 8, generator=g) for _ in range(3)]
        cs = [torch.diag(torch.rand(8, generator=g) + 0.1) for _ in range(3)]
        ref = gram_merge_linear(w0, c0, ws, cs)
        for perm in itertools.permutations(range(3)):
            got = gram_merge_linear(w0, c0, [ws[i] for i in perm], [cs[i] for i in perm])
            torch.testing.assert_close(ref, got, atol=1e-6, rtol=1e-6)

    def test_merge_gast_cov_exact_permutation_invariance(self):
        ctx = contexts(SOURCE + EXPERT[:3], 'cpu')
        g = torch.Generator().manual_seed(99)
        shapes = {
            'top.layers.0.to_qkv.w0': (24, 16),
            'head.spatial_proj.weight': (32, 40),
            'head.spatial_readout.weight': (65 * 32, 768),
            'head.tokens.weight': (128, 40),
            'head.attention.in_proj_weight': (384, 128),
        }
        base = {k: torch.randn(s, generator=g) for k, s in shapes.items()}
        experts = {t: {k: v + 0.02 * torch.randn(v.shape, generator=g) for k, v in base.items()} for t in EXPERT[:3]}
        sketches = {}
        for role in ['source', *EXPERT[:3]]:
            sketches[role] = {
                'top.layers.0.to_qkv.w0': dict(factor=torch.randn(16, 8, generator=g).half(), tr_mean=1.0, anisotropy=5.0),
                'head.tokens.weight': dict(factor=torch.randn(40, 8, generator=g).half(), tr_mean=1.0, anisotropy=8.0),
            }
        first = merge_gast_cov('reve', base, experts, sketches, ctx)
        rev = merge_gast_cov('reve', base, dict(reversed(experts.items())), sketches, ctx)
        self.assertEqual(set(first), set(base))
        for k in first:
            self.assertTrue(torch.equal(first[k], rev[k]), f'Permutation mismatch in {k}')

    def test_router_selection_modes(self):
        # 2 models, 2 trials, 3 classes
        logits = torch.tensor([
            [[4.0, -2.0, -2.0], [0.1, 0.1, 0.1]],   # Model 0: confident class 0 on trial 0, flat on trial 1
            [[0.0, 0.0, 0.0], [-3.0, 5.0, -3.0]],   # Model 1: flat on trial 0, confident class 1 on trial 1
        ])
        expected_routed = torch.tensor([[4.0, -2.0, -2.0], [-3.0, 5.0, -3.0]])
        for mode in ('router_max_prob', 'router_max_margin', 'router_min_entropy'):
            torch.testing.assert_close(select_logits_from_bank(logits, mode), expected_routed)
        torch.testing.assert_close(select_logits_from_bank(logits, 'ensemble_6x'), logits.mean(dim=0))
        torch.testing.assert_close(select_logits_from_bank(logits, 'router_prompt_sim', prompt_idx=1), logits[1])


if __name__ == '__main__':
    unittest.main()
