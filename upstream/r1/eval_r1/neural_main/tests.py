import unittest
from collections import defaultdict
import numpy as np
from matrix import groups,jobs,AM,ARMS
from plh_policy_v2 import FBLProgressiveControllerV2,dense,split,pilot_variance,phy
from fbl_phase_v2 import failure,outcomes,W,X,ppv
from report import infer,holm


class Tests(unittest.TestCase):
    def test_outcomes(self):
        e,h=failure(5+2*X,2048,544,952,1.,1.4)
        d=ppv(5+2*X,1536,408,1.)
        a,b,c=outcomes(e,h,d)
        self.assertAlmostEqual(a+b+c,1.)
        self.assertLess(a,e@W)
        self.assertAlmostEqual(c,((1-e)*(1-d))@W)
        self.assertAlmostEqual(outcomes(e,h,d,eco=True)[1],1-a)

    def test_control(self):
        for kind in ('I1','I2','I3','P'):
            self.assertEqual(dense(kind).shape,(4,64,9))
        c=FBLProgressiveControllerV2()
        self.assertAlmostEqual(c.process,3.24)
        c.observe(9,0.,3)
        self.assertAlmostEqual(c.var,9.73)
        for _ in range(200): c.observe(9)
        self.assertAlmostEqual(c.sigma,.1)
        for price in (0.,.25,.60,1.20,2.50):
            c.lambda_re=price
            for grant in phy.BUDGETS[:-1]:
                b=phy.Budget(grant)
                a=c.select(500,12,b.n_data,False,b.n_pilot)
                self.assertEqual(a.n1%8,0)
                self.assertEqual(a.n1+a.n2,b.n_data)
                self.assertEqual(a.caps[0],phy.cap(a.mcs,a.n1*2))
                if a.mode in ('G0','PLH'):
                    self.assertEqual(a.expected_re,grant)
                else:
                    self.assertAlmostEqual(a.expected_re,b.n_pilot+a.n1+a.n2*a.first_bler)

    def test_matrix(self):
        grants=defaultdict(lambda:1344)
        self.assertEqual(len(jobs(grants)),4800)
        self.assertEqual(len(grants),15)
        self.assertEqual(len(list(groups(grants))),46)
        for j in jobs(grants):
            if j[0]==AM:
                pilot=phy.n_pilot(j[3])
                self.assertGreaterEqual(split(j[3]-pilot,.75)+pilot,1024)

    def test_stats(self):
        r=infer(np.ones((50,5)),True)
        self.assertEqual(r['rgb8_psnr_db']['p'],2/1024)
        test=[dict(p=p) for p in (.01,.015,.02,.6)]
        holm(test)
        self.assertTrue(np.allclose([r['p_holm'] for r in test],[.04,.045,.045,.6]))


if __name__=='__main__': unittest.main()
