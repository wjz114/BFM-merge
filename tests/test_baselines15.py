import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/baselines15'))
from operators import jnsp, peer_residual, wudi


class BaselineTests(unittest.TestCase):
    def test_projection(self):
        a = torch.tensor([[4., 0.], [0., 1.]])
        b = torch.tensor([[0., 2.], [1., 0.]])
        expected = torch.tensor([[4., 2.], [0., 0.]])
        torch.testing.assert_close(jnsp([a, b], 1), expected)
        torch.testing.assert_close(jnsp([b, a], 1), expected)
        torch.testing.assert_close(jnsp([a, torch.zeros_like(a)]), a)
        col = torch.tensor([[1.], [0.]])
        torch.testing.assert_close(peer_residual(a, [col, col]), torch.tensor([[0., 0.], [0., 1.]]))

    def test_wudi_objective(self):
        x = torch.tensor([[[1., 2.], [3., 4.]], [[2., 1.], [3., 1.]]], dtype=torch.float64)
        expected = torch.nn.Parameter(x.sum(0))
        opt = torch.optim.Adam([expected], lr=1e-5)
        for _ in range(300):
            opt.zero_grad()
            error = (expected - x) @ x.transpose(1, 2)
            (error.square().sum((1, 2)) / x.square().sum((1, 2))).sum().backward()
            opt.step()
        torch.testing.assert_close(wudi(list(x)), expected, atol=1e-10, rtol=0)
        zero = torch.zeros(2, 2)
        torch.testing.assert_close(wudi([zero, zero]), zero)


if __name__ == '__main__':
    unittest.main()
