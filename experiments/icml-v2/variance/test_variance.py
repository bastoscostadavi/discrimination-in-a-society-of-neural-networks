"""Tests for the prior, control points, crossing convention and camp diagnostic."""
import csv
import unittest
from analyze import camps, crossing, I, J
from sweep import (HERE, LUNA, M25, M35, MEAN, N, P, PAPER, SD, W, model, np, priors)


class VarianceTests(unittest.TestCase):
    def test_priors(self):
        _, unit, _, _ = model.initial(2026121712)
        x = priors(unit)
        np.testing.assert_array_equal(x[0],np.zeros_like(unit))
        np.testing.assert_array_equal(x[J],unit)
        np.testing.assert_allclose(x[I],unit*LUNA/PAPER)
        for i,sd in enumerate(SD):
            self.assertTrue((np.abs(x[i]) <= np.sqrt(3)*sd).all())
            np.testing.assert_array_equal(priors(-unit)[i],-x[i])
        np.testing.assert_allclose(x[-2], x[-1]-MEAN)
        with (HERE.parent/"initial-trust/luna/centering.csv").open() as f:
            raw = next(r for r in csv.DictReader(f)
                       if r["phase"]=="heldout" and r["field"]=="mu" and float(r["probability_25"])!=.5)
        for key,value in (("mu25",M25),("mu35",M35),("probability_25",W),
                          ("mean_mu",MEAN),("sd_mu",np.sqrt(W*(1-W))*(M25-M35))):
            self.assertAlmostEqual(value,float(raw[key]),places=6)
        self.assertEqual(LUNA,float(raw["sd_mu"]))

    def test_first_upward(self):
        freq = [[0.,.25,.75,.05],[.5,.8,1.,0.],[.2,.3,.1,0.],[0.,.5,.5,.7]]
        np.testing.assert_allclose(crossing(freq,x=np.array([0.,1.,3.,7.])),
                                   [2.,0.,np.nan,1.],equal_nan=True)

    def test_opposite_camps(self):
        votes = np.zeros((5,N,P),dtype=bool)
        votes[:,5:] = True
        votes[:,:,2] = ~votes[:,:,2]
        votes[1,4] = votes[1,-1] # 36/40 is already consensus
        votes[2,4,1] = ~votes[2,4,1]
        votes[3] = True
        signs = np.full((5,2),N*(N-1))
        signs[4,1] -= 1
        np.testing.assert_array_equal(camps(votes,signs),[True,False,False,False,False])


if __name__=="__main__":
    unittest.main()
