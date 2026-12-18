import unittest
import numpy as np
from analyze import MAPPING, Resampling, WithinTask, terms, holm

class TestSubjectStats(unittest.TestCase):
    def test_cluster_mapping(self):
        for sensitivity, n in ((False,118),(True,88)):
            r=Resampling(sensitivity)
            self.assertEqual(r.n,n)
            np.testing.assert_array_equal(r.ids["MI_OpenBMI"],r.ids["SSVEP_OpenBMI"])
            num={};den={}
            for d,v in MAPPING.items():
                C=1+max(int(k) for row in v["subjects"] for k in row["label_counts"])
                den[d]=np.array([[row["label_counts"].get(str(c),0) for c in range(C)] for row in v["subjects"]])
                num[d]=den[d]*.001
            rr=r.analyze(num,den)
            for k in ("delta_pp","ci_low","ci_high"):
                self.assertAlmostEqual(rr[k],1.0,places=8)

    def test_exact_small_cohort(self):
        r=WithinTask("MI_BCIC_IV2a")
        ca=np.array([[[3,1],[1,3]],[[3,1],[1,3]]],float)
        cb=np.array([[[2,2],[2,2]],[[2,2],[2,2]]],float)
        out=r.analyze(ca,cb)
        self.assertEqual(out["p"],.5)
        self.assertEqual(out["delta_pp"],25)

    def test_metric_weights_holm(self):
        for m in ("ten","auc","retention","plasticity","fwt"):
            self.assertAlmostEqual(sum(w for _,_,w in terms(m)),1)
        self.assertAlmostEqual(sum(w for _,_,w in terms("bwt")),0)
        rows=[dict(p=.04),dict(p=.01),dict(p=.03)]
        holm(rows)
        np.testing.assert_allclose([r["p_holm"] for r in rows],[.06,.03,.06])

if __name__=="__main__":unittest.main()
