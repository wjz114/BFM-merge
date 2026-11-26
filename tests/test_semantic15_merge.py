import sys
import unittest
from pathlib import Path

# Run in isolation because the experiments own distinct task layouts.
import subprocess

class TestDamping(unittest.TestCase):
    def test_nontext_residual(self):
        root=Path(__file__).resolve().parents[1]/'experiments/semantic15'
        check="""import torch
from merge import Integration
base={'projection':torch.tensor([2.,4.])}
for mode,want in [('mean',[3.,5.]),('damped',[2.5,4.5])]:
    merger=Integration(base,{},'blockwise',mode)
    merger.add('arrival',{'projection':torch.tensor([4.,6.])})
    torch.testing.assert_close(merger.render()['projection'],torch.tensor(want))
"""
        subprocess.run([sys.executable,'-B','-c',check],cwd=root,check=True)
