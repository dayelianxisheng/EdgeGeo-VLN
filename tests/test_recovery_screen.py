import unittest
from types import SimpleNamespace as NS
import torch
from edgegeo.methods.recovery_screen import SCREENS,RecoveryScreen,teacher_distribution
from edgegeo.methods.recovery_options import RouteState
from edgegeo.methods.failure_recovery import Fork
from edgegeo.experiments.catalog import resolve
from experiments.etpnav.failure_recovery.screen import objective
from scripts.recovery_report import check_traces


class TestScreens(unittest.TestCase):
    def setUp(self):
        self.ids=[None,'A','B','C','n','x','y','z','local']
        self.x=torch.randn(9,768,requires_grad=True)
        self.raw=torch.tensor([0.]+[float('-inf')]*3+[5.,4.,3.,2.,1.])
        self.g=NS(node_pos={'C':(0,0,0)},shortest_dist={'C':{'A':2.,'B':1.,'C':0.}},
                  ghost_fronts={'n':['C'],'x':['A'],'y':['A'],'z':['B'],'local':['C']})
        self.g.front_to_ghost_dist=lambda i:(0.,self.g.ghost_fronts[i][0])

    def sample(self,mode):
        model=RecoveryScreen(mode)
        state=RouteState()
        state.misses.update(A=.1,B=.2)
        for i in (5,6,7):
            g=self.ids[i]
            state.alternatives[g]={self.g.ghost_fronts[g][0]:Fork(0,-1.,self.x[i].detach())}
        state.moon_window=[5.]
        d=model.score(state,self.g,'C',self.ids,self.raw,self.x,1)
        return model,d

    def trace(self,d,cut):
        r=dict(episode='e',step=2,native='n',executed=self.ids[d.choose(cut)],changed=d.choose(cut)!=4,
               fronts=d.fronts,alternatives=[self.ids[i] for i in d.indices],diagnostics=d.diagnostics,**d.trace())
        return check_traces([r],{'e'},cut)[1]

    def test_history_and_fork(self):
        for mode in ['moon_history','moon_fork']:
            m,d=self.sample(mode)
            self.assertEqual(d.indices,[5,6,7])
            loss=objective([(d.logits[1:],torch.tensor([1.,0.,0.]))],mode)
            loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in m.ranker.parameters()))
            self.assertTrue(all(p.grad is None for p in m.judge.parameters()))
            self.assertIsNone(self.x.grad)
            d.logits=torch.tensor([0.,1.,1.,1.3])
            self.assertEqual(d.choose(-100),7 if mode=='moon_history' else 5)
            self.assertIn('e',self.trace(d,-100))
            self.assertFalse(self.trace(d,100))

    def test_signed_gate(self):
        m,d=self.sample('moon_keep')
        self.assertIn(8,d.indices)
        objective([(d.payoff,2)],m.mode).backward()
        self.assertTrue(all(p.grad is None for p in m.ranker.parameters()))
        self.assertGreater(float(m.gain[-1].weight.grad.abs().sum()),0)
        for logits,accept in [([0.,2.,0.],False),([0.,2.,1.],True),([1.,2.,0.],False)]:
            d.payoff=torch.tensor(logits)
            self.assertEqual(bool(self.trace(d,-100)),accept)
            self.assertFalse(self.trace(d,100))

    def test_budget_and_ties(self):
        for mode in SCREENS:
            self.assertEqual(resolve("failure_recovery/"+mode,"train")["settings"]["iterations"],300)
        self.assertEqual(teacher_distribution([2,1,1]),[0,.5,.5])
