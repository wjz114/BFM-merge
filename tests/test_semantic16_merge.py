import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/semantic16'))
from merge import Integration, frames
from train import contexts
from data import SOURCE, EXPERT


class TestSemanticIntegration(unittest.TestCase):
    def test_averaging_includes_source_once(self):
        base = {'x':torch.tensor([2.,4.])}
        merger = Integration(base,{},'uniform')
        merger.add('a',{'x':torch.tensor([4.,6.])})
        merger.add('b',{'x':torch.tensor([6.,8.])})
        torch.testing.assert_close(merger.render()['x'],torch.tensor([4.,6.]))

    def test_controls_preserve_within_task_geometry(self):
        tasks = SOURCE+EXPERT
        ctx = contexts(tasks,'cpu')
        for mode in ('task_id','shuffle','manual'):
            real, visible = frames(tasks,ctx,mode,'cpu')
            start = 0
            for name in tasks:
                end = start+len(ctx[name][1])
                x,y=real[start:end],visible[start:end]
                torch.testing.assert_close(x @ x.T,y @ y.T,rtol=1e-4,atol=1e-5)
                start=end
            self.assertFalse(torch.allclose(real @ real.T,visible @ visible.T))

    def test_zero_expert_update_preserves_readout(self):
        ctx = contexts(SOURCE+EXPERT[:1],'cpu')
        base = {'bias':torch.tensor([0.]),'readout':torch.ones(1,768)}
        merger = Integration(base,ctx,'language')
        merger.add(EXPERT[0],base)
        torch.testing.assert_close(merger.render()['readout'],base['readout'])
