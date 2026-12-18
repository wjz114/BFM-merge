import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/baselines15/factorial'))
from run import average, map_blocks
from factorial_stats import CELLS, contrasts


class FactorTests(unittest.TestCase):
    def test_transport_linear_blocks_only(self):
        w = torch.tensor([[1.], [2.], [3.], [4.], [9.]])
        swap = torch.tensor([[0., 1.], [1., 0.]])
        mapped = map_blocks(w, swap, 2)
        torch.testing.assert_close(mapped, torch.tensor([[2.], [1.], [4.], [3.], [9.]]))
        torch.testing.assert_close(average([w, mapped]), torch.tensor([[1.5], [1.5], [3.5], [3.5], [9.]]))

    def test_contrast_scales(self):
        v = np.array([10 + 2*s + 3*p + 4*t + 5*p*t + 6*s*p*t
                      for s, p, t in (map(int, c) for c in CELLS)])
        w = contrasts()
        for name, expected in [('S', 3.5), ('PT', 8.), ('SPT', 6.),
                               ('PT_given_S0', 5.), ('PT_given_S1', 11.),
                               ('full_minus_without_T', 15.)]:
            self.assertAlmostEqual(w[name] @ v, expected)
        self.assertTrue(all(np.isclose(x.sum(), 0) for x in w.values()))


if __name__ == '__main__':
    unittest.main()
