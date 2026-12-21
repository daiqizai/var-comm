"""Neural G0 OLLA with identical margins and offset dynamics to R1 B2/B3."""
import math
import numpy as np
from arena_r1 import phy_r1 as phy
from neural_r1.fbl_controller import Action


def pilot_penalty(ch):
    return 10*math.log10(1+float(ch.err_var.mean())/ch.noise)


class CalibratedOLLA:
    def __init__(self,n=None):
        self.n = n
        self.offset = 0.
        self.target_bler = .05

    def estimate(self,ch):
        if self.n is not None and self.n!=ch.n_re:
            raise ValueError('inconsistent grant')
        margin = 1.95 if ch.rho==1. else 1.25+7.5*(1-ch.rho**2)
        return ch.predicted_db-pilot_penalty(ch)-margin+self.offset

    def select(self,ch,mode='full'):
        thresholds = phy.thresholds(n_re=ch.n_re,mode=mode)
        return int(max(np.flatnonzero(thresholds<=self.estimate(ch)),default=0))

    def plan(self,ch):
        m = self.select(ch)
        n = ch.budget.n_data
        return Action('G0',1.,n,0,m,None,(int(phy.cap(m,2*n)),),0,0,0,0.,0.,0.,ch.n_re,0.),self.estimate(ch)

    def update(self,ack):
        delta = .5*self.target_bler/(1-self.target_bler) if ack else -.5
        self.offset = min(1.,max(-12.,self.offset+delta))
