"""Regression checks for the operators used in the registered confirmation."""
import itertools
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/gast_dual15'))
from integration import protected, transport, tikhonov, merge
from data import SOURCE, EXPERT, LABELS
from head import contexts

class GastTests(unittest.TestCase):
    def test_parallel_and_orthogonal_gain(self):
        base=torch.zeros(2,2)
        delta=torch.tensor([[4.,2.],[6.,8.]])
        out=protected(base,{'a':delta},torch.tensor([[1.],[0.]]),1,.25)
        torch.testing.assert_close(out,torch.tensor([[2.,1.],[1.5,2.]]))

    def test_protected_permutations(self):
        g=torch.Generator().manual_seed(13)
        changes={d:torch.randn(6,8,generator=g) for d in 'abc'}
        args=(torch.eye(6),2,.6)
        first=protected(torch.zeros(6,8),changes,*args)
        for order in itertools.permutations(changes):
            actual=protected(torch.zeros(6,8),{d:changes[d] for d in order},*args)
            self.assertTrue(torch.equal(first,actual))

    def test_transport_identity_and_orientation(self):
        w=torch.tensor([[1.,2.,0.],[0.,1.,0.]],dtype=torch.float64)
        q=torch.tensor([[0.,1.],[-1.,0.]],dtype=w.dtype)
        eye=torch.eye(2,dtype=w.dtype)
        torch.testing.assert_close(transport(w,w,1e-12),eye)
        torch.testing.assert_close(transport(w,q@w,0),q.T)
        torch.testing.assert_close(transport(w,3*w,.02),transport(w,w,.02))

    def test_filter_spectrum_and_source_weight(self):
        g=torch.diag(torch.tensor([2.,.001,0.],dtype=torch.float64))
        y=torch.ones(3,1,dtype=g.dtype)
        expected=torch.tensor([[.5/(1+.35**2)],[.001/(.001**2+.35**2)],[0]],dtype=g.dtype)
        torch.testing.assert_close(tikhonov(g,y,1),expected)

    def test_full_permutation(self):
        ctx=contexts(SOURCE+EXPERT[:2],'cpu')
        g=torch.Generator().manual_seed(9)
        shapes={'head.spatial_proj.weight':(32,40),'head.spatial_readout.weight':(65*32,768),
                'head.tokens.weight':(128,160),'head.attention.in_proj_weight':(384,128)}
        base={k:torch.randn(s,generator=g) for k,s in shapes.items()}
        experts={t:{k:v+.01*torch.randn(v.shape,generator=g) for k,v in base.items()} for t in EXPERT[:2]}
        a=merge('cb',base,experts,ctx,'gast_mean')
        b=merge('cb',base,dict(reversed(experts.items())),ctx,'gast_mean')
        self.assertEqual(set(a),set(base))
        self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))

if __name__=='__main__':
    unittest.main()
